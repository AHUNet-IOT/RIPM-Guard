"""Graph-temporal encoding and probability recurrences from Section IV-A/B."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .constants import ABLATIONS


class RIPMNet(nn.Module):
    """Graph-temporal source and infection estimation; adjacency is [sender, recipient]."""

    def __init__(self, input_dim: int, hidden_dim: int = 192,
                 dropout: float = 0.25, ablation: str = "none"):
        super().__init__()
        if ablation not in ABLATIONS:
            raise ValueError(f"unsupported ablation={ablation!r}")
        if hidden_dim < 2:
            raise ValueError("hidden_dim must be at least 2")
        self.ablation = ablation
        self.hidden_dim = hidden_dim
        self.use_temporal_state = ablation != "no_temporal_state"
        self.use_topology = ablation != "no_topology_propagation"
        self.use_source_conditioning = ablation != "no_source_conditioning"
        self.input_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                        nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.self_lin = nn.Linear(hidden_dim, hidden_dim)
        if self.use_topology:
            self.in_lin = nn.Linear(hidden_dim, hidden_dim)
            self.out_lin = nn.Linear(hidden_dim, hidden_dim)
            self.graph_gate = nn.Linear(3 * hidden_dim, hidden_dim)
            self.influence_head = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim),
                                                nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        if self.use_temporal_state:
            self.cell = nn.GRUCell(hidden_dim, hidden_dim)
            self.source_memory_logit = nn.Parameter(torch.tensor(0.85))
        self.source_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # xi = [h || e || p_previous], without task-specific extra inputs.
        if self.use_temporal_state:
            self.onset_head = self._head(hidden_dim + 2, hidden_dim, dropout)
            self.recovery_head = self._head(hidden_dim + 2, hidden_dim, dropout)
        else:
            self.infected_head = self._head(hidden_dim + 2, hidden_dim, dropout)

    @staticmethod
    def _head(input_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim // 2),
                             nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))

    @staticmethod
    def normalized_adj(adj: torch.Tensor):
        eye = torch.eye(adj.shape[-1], device=adj.device, dtype=adj.dtype)
        outgoing, incoming = adj + eye, adj.transpose(-1, -2) + eye
        return (outgoing / outgoing.sum(-1, keepdim=True).clamp_min(1e-6),
                incoming / incoming.sum(-1, keepdim=True).clamp_min(1e-6))

    def graph(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        base = self.input_proj(x)
        own = self.self_lin(base)
        if not self.use_topology:
            return F.gelu(own)
        outgoing, incoming = self.normalized_adj(adj)
        in_msg, out_msg = self.in_lin(incoming @ base), self.out_lin(outgoing @ base)
        gate = torch.sigmoid(self.graph_gate(torch.cat([own, in_msg, out_msg], -1)))
        return F.gelu(own + gate * in_msg + (1 - gate) * out_msg)

    def edge_weights(self, sender, recipient, adj):
        if not self.use_topology:
            return torch.zeros_like(adj)
        n = adj.shape[-1]
        src = sender.unsqueeze(2).expand(-1, n, n, -1)
        dst = recipient.unsqueeze(1).expand(-1, n, n, -1)
        # Shared f_alpha(psi); adjacency masks the output, not a fourth input.
        return torch.sigmoid(self.influence_head(torch.cat([src, dst, src * dst], -1)).squeeze(-1)) * adj

    @staticmethod
    def noisy_or(scores, dim=1):
        return 1 - torch.prod(1 - scores.clamp(0, 1), dim=dim)

    @staticmethod
    def _drop_features(x, rate):
        if not 0 <= rate < 1:
            raise ValueError("feature dropout must be in [0, 1)")
        if rate <= 0:
            return x
        keep = (torch.rand_like(x) > rate).to(dtype=x.dtype)
        return x * keep / max(1e-6, 1.0 - rate)

    @staticmethod
    def _drop_edges(adj, rate):
        if not 0 <= rate < 1:
            raise ValueError("edge dropout must be in [0, 1)")
        if rate == 0:
            return adj
        return adj * (torch.rand_like(adj) > rate).to(adj.dtype)

    def forward(self, x, adj, mask, feature_dropout=0., edge_dropout=0.):
        b, t_len, n, _ = x.shape
        x = self._drop_features(x, feature_dropout if self.training else 0.)
        adjacency = self._drop_edges(adj, edge_dropout if self.training else 0.)
        adjacency = adjacency * mask.unsqueeze(-1) * mask.unsqueeze(-2)
        eye = torch.eye(n, device=x.device, dtype=x.dtype)
        adjacency = adjacency * (1 - eye)
        if not self.use_topology:
            adjacency = torch.zeros_like(adjacency)
        previous_hidden = x.new_zeros((b, n, self.hidden_dim))
        previous_evidence = x.new_zeros((b, n))
        previous_source = x.new_zeros((b, n))
        previous_infected = x.new_zeros((b, n))
        previous_active = x.new_zeros((b, n))
        result = {}
        memory = torch.sigmoid(self.source_memory_logit) if self.use_temporal_state else 0.
        for t in range(t_len):
            active, adj_t = mask[:, t], adjacency[:, t]
            graph_hidden = self.graph(x[:, t], adj_t)
            if self.use_temporal_state:
                update = self.cell(graph_hidden.reshape(b * n, -1),
                                   previous_hidden.reshape(b * n, -1)).reshape(b, n, -1)
                hidden = torch.where(active.unsqueeze(-1).bool(), update, previous_hidden)
            else:
                hidden = graph_hidden * active.unsqueeze(-1)
            evidence = self.source_head(hidden).squeeze(-1) + memory * previous_evidence
            source_prob = torch.sigmoid(evidence) * active
            alpha_hist, exposure_hist = torch.zeros_like(adj_t), torch.zeros_like(source_prob)
            if self.use_temporal_state and t > 0:
                hist_adj = adj_t * previous_active.unsqueeze(-1)
                alpha_hist = self.edge_weights(previous_hidden, hidden, hist_adj)
                sender_score = (1 - (1 - previous_source) * (1 - previous_infected)
                                if self.use_source_conditioning else previous_infected)
                exposure_hist = self.noisy_or(alpha_hist * sender_score.unsqueeze(-1))
            alpha_cur, exposure_cur = torch.zeros_like(adj_t), torch.zeros_like(source_prob)
            if self.use_source_conditioning:
                alpha_cur = self.edge_weights(hidden, hidden, adj_t)
                exposure_cur = self.noisy_or(alpha_cur * source_prob.unsqueeze(-1))
            exposure = 1 - (1 - exposure_hist) * (1 - exposure_cur)
            state = previous_infected if self.use_temporal_state else torch.zeros_like(previous_infected)
            transition = torch.cat([hidden, exposure.unsqueeze(-1), state.unsqueeze(-1)], -1)
            if self.use_temporal_state:
                onset_logits = self.onset_head(transition).squeeze(-1)
                recovery_logits = self.recovery_head(transition).squeeze(-1)
                onset, recovery = torch.sigmoid(onset_logits) * active, torch.sigmoid(recovery_logits) * active
                infected = ((1 - state) * onset + state * (1 - recovery)) * active
            else:
                onset_logits = self.infected_head(transition).squeeze(-1)
                onset = torch.sigmoid(onset_logits) * active
                recovery_logits, recovery = torch.zeros_like(onset_logits), torch.zeros_like(onset)
                infected = onset
            malicious = 1 - (1 - source_prob) * (1 - infected)
            values = dict(source_logits=evidence * active, source_prob=source_prob,
                          infected_logits=torch.logit(infected.clamp(1e-6, 1 - 1e-6)), infected_prob=infected,
                          onset_logits=onset_logits, onset_prob=onset,
                          recovery_logits=recovery_logits, recovery_prob=recovery,
                          malicious_prob=malicious, malicious_logits=torch.logit(malicious.clamp(1e-6, 1 - 1e-6)),
                          alpha_hist=alpha_hist, alpha_cur=alpha_cur, exposure_hist=exposure_hist,
                          exposure_cur=exposure_cur, exposure=exposure,
                          influence=torch.maximum(alpha_hist, alpha_cur), adjacency=adj_t, representation=hidden)
            for key, value in values.items():
                result.setdefault(key, []).append(value)
            previous_hidden = hidden
            previous_evidence = torch.where(active.bool(), evidence, previous_evidence)
            previous_source = torch.where(active.bool(), source_prob, previous_source)
            previous_infected = torch.where(active.bool(), infected, previous_infected)
            previous_active = active
        return {key: torch.stack(value, dim=1) for key, value in result.items()}
