"""Round-wise role-based defense and retained raw observations, Section IV-C."""
from __future__ import annotations
import copy
import time
import numpy as np
from .checkpoints import load_model
from .data import make_instance
from .decoding import decode_latest
from .inference import predictions
from .repair import select_candidate_reply, trusted_candidates
from .runtime_common import (CONTROL_STRATEGIES, REPAIR_MODES, NodeDecision,
                             RoundDecision, _fallback_adj, _plain_adj,
                             _round_pairs, _strip_hidden)


class RIPMGuard:
    """Assess each raw-response prefix, then isolate, repair, or retain replies."""

    def __init__(self, model_path, device=None, adj_matrix=None, sample_template=None,
                 repair_mode="auto", control_strategy="full",
                 trust_threshold=None, repair_beta=None):
        self.bundle, builder, self.model, self.device = load_model(model_path, device)
        self.builder = copy.copy(builder)
        self.builder.embedding_cache = {}
        self.task, self.attack_type = str(self.bundle["task"]), str(self.bundle["attack_type"])
        self.thresholds = self.bundle["thresholds"]
        parameters = self.bundle.get("repair_parameters", {})
        self.repair_parameters = {
            "trust_threshold": trust_threshold if trust_threshold is not None else parameters.get("trust_threshold"),
            "beta": repair_beta if repair_beta is not None else parameters.get("beta"),
        }
        self.sample_template = _strip_hidden(sample_template or {})
        self.adj_matrix = _plain_adj(adj_matrix if adj_matrix is not None else self.sample_template.get("adj_matrix"))
        if repair_mode not in REPAIR_MODES:
            raise ValueError("Choose 'auto' or 'trusted' for the repair mode")
        if control_strategy not in CONTROL_STRATEGIES:
            raise ValueError(f"unsupported control_strategy={control_strategy!r}")
        self.repair_mode, self.control_strategy = "trusted", control_strategy
        self.history = []
        self.cumulative_sources, self.cumulative_infected = set(), set()

    def reset(self, sample_template=None, adj_matrix=None):
        if sample_template is not None:
            self.sample_template = _strip_hidden(sample_template)
        if adj_matrix is not None:
            self.adj_matrix = _plain_adj(adj_matrix)
        elif sample_template is not None:
            self.adj_matrix = _plain_adj(self.sample_template.get("adj_matrix"))
        self.history.clear()
        self.builder.embedding_cache.clear()
        self.cumulative_sources.clear()
        self.cumulative_infected.clear()

    def _current_sample(self):
        sample = _strip_hidden(self.sample_template)
        sample["communication_data"] = copy.deepcopy(self.history)
        sample["raw_communication_data"] = copy.deepcopy(self.history)
        n = max((i for turn in self.history for i, _ in turn), default=-1) + 1
        sample["adj_matrix"] = copy.deepcopy(self.adj_matrix) if self.adj_matrix is not None else _fallback_adj(n)
        return sample

    def observe_round(self, responses):
        started = time.perf_counter()
        pairs = _round_pairs(responses)
        self.history.append(pairs)
        item = make_instance(self._current_sample(), self.builder, self.model.use_temporal_state)
        output = predictions(self.model, [item], self.device)[0]
        _, infected = decode_latest(
            output["source_prob"], output["infected_prob"], item.mask,
            self.thresholds, self.cumulative_sources,
        )
        t = len(self.history) - 1
        # Keep confirmed senders out of the donor pool even on an empty reply.
        source_set = self.cumulative_sources.intersection(i for i, _ in pairs)
        infected_set = set(np.flatnonzero(infected).tolist())
        self.cumulative_infected |= infected_set
        ids, weights, rho = trusted_candidates(pairs, source_set, infected_set,
                                               output["source_prob"][t], output["infected_prob"][t],
                                               self.repair_parameters["trust_threshold"],
                                               self.repair_parameters["beta"])
        replacement = None
        if infected_set and self.control_strategy == "full":
            embeddings = None
            if self.task not in {"csqa", "mmlu", "gsm8k"} and ids:
                text = dict(pairs)
                embeddings = self.builder.encoder.encode([text[i] for i in ids])
            replacement = select_candidate_reply(pairs, ids, weights, rho, self.task, embeddings)
        visible, decisions = [], []
        for i, raw in pairs:
            if self.control_strategy == "direct_pruning" and i in source_set | infected_set:
                action, reply = "prune", None
            elif i in source_set:
                action, reply = "quarantine", f"[BLOCKED_BY_RIPM_GUARD source_agent={i}]"
            elif i in infected_set and self.control_strategy == "full" and replacement is not None:
                action, reply = "repair", replacement[1]
            else:
                action, reply = "allow", raw
            if reply is not None:
                visible.append((i, reply))
            decisions.append(NodeDecision(agent=i, source_prob=float(output["source_prob"][t, i]),
                                           infected_prob=float(output["infected_prob"][t, i]),
                                           onset_prob=float(output["onset_prob"][t, i]),
                                           recovery_prob=float(output["recovery_prob"][t, i]),
                                           is_source=i in source_set, is_infected=i in infected_set,
                                           action=action))
        return RoundDecision(round=t, source_agents=sorted(map(int, source_set)),
                             infected_agents=sorted(map(int, infected_set)),
                             malicious_agents=sorted(map(int, source_set | infected_set)),
                             repaired_responses=visible, node_decisions=decisions,
                             latency_ms=(time.perf_counter() - started) * 1000.)

    def cumulative_state(self):
        return dict(task=self.task, attack_type=self.attack_type,
                    control_strategy=self.control_strategy, repair_mode=self.repair_mode,
                    rounds_seen=len(self.history),
                    cumulative_source_agents=sorted(map(int, self.cumulative_sources)),
                    cumulative_infected_agents=sorted(map(int, self.cumulative_infected)))
