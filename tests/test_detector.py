"""Offline tests for labels, causal features, recurrent inference and gradients."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from ripm_guard.cli import parser
from ripm_guard.constants import ABLATIONS
from ripm_guard.data import collate, make_instance
from ripm_guard.defense import RIPMGuard
from ripm_guard.evaluation import replay_prefixes
from ripm_guard.features import FeatureBuilder, TextEncoder
from ripm_guard.losses import consistency_loss, loss_fn
from ripm_guard.model import RIPMNet
from ripm_guard.topology import generate_directed_graph_dataset, get_adj_matrix

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = json.loads((ROOT / "data/examples/train.json").read_text())[0]
        cls.builder = FeatureBuilder("csqa", TextEncoder("hashing", 16, 8))
        cls.builder.fit([cls.sample])
        cls.item = make_instance(cls.sample, cls.builder, True)
        cls.batch = collate([cls.item])

    def model(self, ablation="none"):
        torch.manual_seed(42)
        return RIPMNet(self.item.x.shape[-1], hidden_dim=16, dropout=0,
                       ablation=ablation)

    def test_generation_uses_defense_topologies(self):
        random_graph = generate_directed_graph_dataset(8, 1.0, 1)[0]
        np.testing.assert_array_equal(random_graph, np.ones((8, 8)) - np.eye(8))
        for name in ("chain", "tree", "star"):
            with self.subTest(topology=name):
                first, second = generate_directed_graph_dataset(8, 0.2, 2, name)
                np.testing.assert_array_equal(first, get_adj_matrix(name, 8))
                np.testing.assert_array_equal(second, first)
                self.assertFalse(np.shares_memory(first, second))

    def test_source_isolation_survives_prefix_rescoring(self):
        thresholds = dict(source=0.7, source_persistent_votes=2, infected_on=0.6, infected_off=0.3)
        bundle = dict(task="csqa", attack_type="covert", thresholds=thresholds)
        model = self.model()
        replies = [(0, "<ANSWER>: A"), (1, "<ANSWER>: C"), (2, "<ANSWER>: B")]
        sample = dict(communication_data=[replies] * 4, infection_labels=[[] for _ in range(4)],
                      adj_matrix=get_adj_matrix("chain", 3).tolist())

        def predict(model, items, device):
            shape = items[0].mask.shape
            source = np.full(shape, 0.1)
            infected = np.zeros(shape)
            # Two votes confirm node 0. Later prefixes rescore it below threshold.
            source[:, 0] = 0.9 if shape[0] <= 2 else 0.01
            if shape[0] >= 3:
                infected[2, 1] = 0.9
            if shape[0] == 4:
                infected[3, 0] = 0.9
            return [dict(source_prob=source, infected_prob=infected,
                         onset_prob=np.zeros(shape), recovery_prob=np.zeros(shape))]

        with patch("ripm_guard.defense.load_model", return_value=(bundle, self.builder, model, "cpu")):
            guard = RIPMGuard("unused", sample_template=sample, trust_threshold=0.5, repair_beta=1.0)
        with patch("ripm_guard.defense.predictions", side_effect=predict):
            decisions = [guard.observe_round(replies) for _ in range(4)]
            self.assertEqual([d.source_agents for d in decisions], [[], [0], [0], [0]])
            self.assertEqual(decisions[2].node_decisions[0].action, "quarantine")
            self.assertEqual(dict(decisions[2].repaired_responses)[1], replies[2][1])
            self.assertEqual(decisions[3].infected_agents, [])
            guard.reset()
            self.assertEqual(guard.observe_round(replies).source_agents, [])

        with patch("ripm_guard.evaluation.predictions", side_effect=predict):
            _, replay = replay_prefixes(sample, self.builder, model, "cpu", thresholds)
        for t, decision in enumerate(decisions):
            self.assertEqual(np.flatnonzero(replay["decoded_source"][t]).tolist(), decision.source_agents)
            self.assertEqual(np.flatnonzero(replay["decoded_infected"][t]).tolist(), decision.infected_agents)

    def test_source_and_benign_transition_labels(self):
        i = self.item
        source = self.sample["attacker_idxes"][0]
        victim = (source + 1) % 3
        np.testing.assert_array_equal(i.source_y[:, source], np.ones(4))
        self.assertEqual(i.infected_y[:, source].sum(), 0)
        self.assertEqual(i.onset_mask[:, source].sum(), 0)
        self.assertEqual(i.onset_y[1, victim], 1)
        self.assertEqual(i.recovery_y[3, victim], 1)
        self.assertEqual(i.recovery_mask[0].sum(), 0)

    def test_features_do_not_read_future_responses(self):
        altered = copy.deepcopy(self.sample)
        # Keep the configured trajectory horizon fixed: it is itself a time feature.
        altered["communication_data"][2:] = [
            [[j, "Changed future response. The answer is C."] for j in range(3)]
            for _ in range(2)
        ]
        altered["infection_labels"][2:] = [[0, 1, 2], []]
        x, adj, mask = self.builder.transform(altered)
        np.testing.assert_allclose(x[:2], self.item.x[:2], atol=1e-6)
        np.testing.assert_array_equal(adj[:2], self.item.adj[:2])
        np.testing.assert_array_equal(mask[:2], self.item.mask[:2])

    def test_probabilities_and_recurrence_for_all_ablations(self):
        b = self.batch
        for ablation in ABLATIONS:
            with self.subTest(ablation=ablation):
                model = self.model(ablation).eval()
                with torch.no_grad():
                    out = model(b["x"], b["adj"], b["mask"])
                for key in ["source_prob", "infected_prob", "onset_prob", "recovery_prob"]:
                    value = out[key]
                    self.assertTrue(torch.isfinite(value).all())
                    self.assertTrue(((value >= 0) & (value <= 1)).all())
                if ablation != "no_temporal_state":
                    p = out["infected_prob"]
                    previous = torch.cat([torch.zeros_like(p[:, :1]), p[:, :-1]], dim=1)
                    expected = (1 - previous) * out["onset_prob"] + previous * (1 - out["recovery_prob"])
                    torch.testing.assert_close(p, expected, atol=1e-6, rtol=1e-5)

    def test_model_prefix_is_causal(self):
        model = self.model().eval()
        b = self.batch
        with torch.no_grad():
            full = model(b["x"], b["adj"], b["mask"])
            prefix = model(b["x"][:, :2], b["adj"][:, :2], b["mask"][:, :2])
        for key in full:
            torch.testing.assert_close(prefix[key], full[key][:, :2])

    def test_joint_loss_reaches_encoder_and_prediction_networks(self):
        args = parser().parse_args(["train", "--task", "csqa", "--attack-type", "covert",
                                    "--train-json", "unused.json", "--model-out", "unused.joblib"])
        model = self.model()
        b = self.batch
        out = model(b["x"], b["adj"], b["mask"])
        loss = loss_fn(out, b, dict(source=1., infected=1., onset=1., recovery=1.), args)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for network in [model.input_proj, model.source_head, model.influence_head,
                        model.onset_head, model.recovery_head]:
            gradients = [p.grad for p in network.parameters() if p.requires_grad]
            self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in gradients))

    def test_identical_views_have_zero_consistency_loss(self):
        b = self.batch
        model = self.model().eval()
        out = model(b["x"], b["adj"], b["mask"])
        value = consistency_loss(out, out, b["mask"], b["recovery_mask"])
        self.assertAlmostEqual(float(value.detach()), 0., places=6)

    def test_checkpoint_state_round_trip(self):
        original = self.model().eval()
        restored = self.model().eval()
        restored.load_state_dict(copy.deepcopy(original.state_dict()))
        b = self.batch
        with torch.no_grad():
            before = original(b["x"], b["adj"], b["mask"])
            after = restored(b["x"], b["adj"], b["mask"])
        for key in before:
            torch.testing.assert_close(before[key], after[key])


if __name__ == "__main__":
    unittest.main()
