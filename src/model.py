import torch
import torch.nn as nn
import torch.nn.functional as F

class ActionConditionedForecaster(nn.Module):
    """Explicitly predicts 4 downstream consequences for EVERY feasible (task, VM) pair:
    1. Critical-path completion impact
    2. Child-task release delay
    3. Next-step fast-VM contention pressure
    4. Downstream tail SLA tardiness risk
    """
    def __init__(self, pair_dim: int = 40, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(pair_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4)
        )

    def forward(self, pair_feats: torch.Tensor) -> torch.Tensor:
        mean_ctx = pair_feats.mean(dim=0, keepdim=True).expand_as(pair_feats)
        inp = torch.cat([pair_feats, mean_ctx], dim=-1)
        return self.net(inp)


class AdaptivePreferenceNet(nn.Module):
    """State-adaptive preference controller producing dynamic weights
    w(t) = [w_M, w_E, w_C, w_L] >= 0 with sum(w(t)) = 1.
    """
    def __init__(self, global_dim: int = 12, hidden_dim: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 4)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, global_state: torch.Tensor) -> torch.Tensor:
        logits = self.net(global_state)
        return F.softmax(logits, dim=-1)


class FAAMORLNetwork(nn.Module):
    """Multi-Objective Dueling Q-Decomposition with Action-Conditioned Future Forecasting
    and State-Adaptive Preferences: Q(s, a) = sum_k w_k(t) * Q_k(s, a).
    """
    def __init__(
        self,
        pair_dim: int = 40,
        global_dim: int = 12,
        hidden_dim: int = 96,
        use_future: bool = True,
        use_adaptive_weights: bool = True,
        use_cross_context: bool = True,
    ):
        super().__init__()
        self.use_future = use_future
        self.use_adaptive_weights = use_adaptive_weights
        self.use_cross_context = use_cross_context

        self.forecaster = ActionConditionedForecaster(pair_dim=pair_dim, hidden_dim=64)
        self.pref_net = AdaptivePreferenceNet(global_dim=global_dim, hidden_dim=48)

        in_dim = pair_dim + 4 + 4 + pair_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.value_heads = nn.Linear(hidden_dim, 4)
        self.adv_heads = nn.Linear(hidden_dim, 4)
        # Auditable linear projection from predicted future consequences directly into Q-values
        self.future_proj = nn.Linear(4, 4, bias=False)

    def forward(self, global_state: torch.Tensor, pair_feats: torch.Tensor):
        n_cand = pair_feats.shape[0]

        if self.use_future:
            future_pred = self.forecaster(pair_feats)
        else:
            future_pred = torch.zeros((n_cand, 4), device=pair_feats.device, dtype=pair_feats.dtype)

        if self.use_adaptive_weights:
            weights = self.pref_net(global_state)
        else:
            weights = torch.full((4,), 0.25, device=pair_feats.device, dtype=pair_feats.dtype)

        if self.use_cross_context:
            ctx = pair_feats.mean(dim=0, keepdim=True).expand_as(pair_feats)
            rel_ctx = pair_feats - ctx
        else:
            rel_ctx = torch.zeros_like(pair_feats)

        w_exp = weights.unsqueeze(0).expand(n_cand, 4)
        joint_inp = torch.cat([pair_feats, future_pred, w_exp, rel_ctx], dim=-1)

        h = self.encoder(joint_inp)
        adv = self.adv_heads(h) + self.future_proj(future_pred)
        val = self.value_heads(h).mean(dim=0, keepdim=True)
        q_vec = val + (adv - adv.mean(dim=0, keepdim=True))

        q_scalar = torch.matmul(q_vec, weights)
        return q_scalar, q_vec, future_pred, weights
