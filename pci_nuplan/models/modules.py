"""PCI Planner model sub-modules.

These are *minimal* PyTorch implementations of the paper's components.
They are written to be practical for nuPlan integration:

- They consume dense embeddings (from an upstream encoder).
- They avoid dependencies on nuPlan internal types.

You can progressively replace these with more faithful versions of your paper
(e.g., explicit edit-token sets, EFEN hypernetwork, beam search, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor], dim: int) -> torch.Tensor:
    """Masked mean along `dim`.

    Args:
        x: Tensor.
        mask: Boolean mask broadcastable to x along `dim`. True=keep.
        dim: Reduce dimension.

    Returns:
        Tensor with `dim` reduced.
    """
    if mask is None:
        return x.mean(dim=dim)
    # Ensure boolean
    mask = mask.bool()
    # Broadcast mask to x
    while mask.dim() < x.dim():
        mask = mask.unsqueeze(-1)
    masked_x = x * mask.to(dtype=x.dtype)
    denom = mask.to(dtype=x.dtype).sum(dim=dim).clamp_min(1.0)
    return masked_x.sum(dim=dim) / denom


class MLP(nn.Module):
    """A small MLP with LayerNorm + GELU."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert num_layers >= 1
        layers = []
        d = in_dim
        for i in range(num_layers - 1):
            layers.append(nn.Linear(d, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TemplatePred:
    """A simplified template prediction.

    For implementation practicality we focus on ego↔agent interactions.

    conflict_logits: [B, A-1] - whether agent conflicts with ego.
    relation_logits: [B, A-1, 2] - {YIELD, GO_FIRST} when conflict is active.

    Notes:
    - In your paper, templates include richer graph structure (agent-agent edges,
      orderings, constraint sets). This structure can be extended later.
    """

    conflict_logits: torch.Tensor
    relation_logits: torch.Tensor


class TemplateExtractorHead(nn.Module):
    """Predicts ego-agent conflict + relation type from embeddings."""

    def __init__(self, embed_dim: int, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        # Pairwise feature projection
        self.pair_mlp = MLP(in_dim=embed_dim * 2, hidden_dim=hidden_dim, out_dim=hidden_dim, num_layers=2, dropout=dropout)
        self.conflict_head = nn.Linear(hidden_dim, 1)
        self.relation_head = nn.Linear(hidden_dim, 2)  # yield vs go-first

    def forward(self, ego_embed: torch.Tensor, agent_embeds: torch.Tensor) -> TemplatePred:
        """Args:
        ego_embed: [B, E]
        agent_embeds: [B, A-1, E]
        """
        B, N, E = agent_embeds.shape
        ego_rep = ego_embed.unsqueeze(1).expand(B, N, E)
        pair = torch.cat([ego_rep, agent_embeds], dim=-1)
        h = self.pair_mlp(pair)
        conflict_logits = self.conflict_head(h).squeeze(-1)  # [B,N]
        relation_logits = self.relation_head(h)  # [B,N,2]
        return TemplatePred(conflict_logits=conflict_logits, relation_logits=relation_logits)


@dataclass
class PreferencePosterior:
    """Gaussian posterior parameters for preferences."""

    mu: torch.Tensor  # [B, A, P]
    logvar: torch.Tensor  # [B, A, P]


class PreferenceEncoderHead(nn.Module):
    """Encodes per-agent preference latent (mean/logvar) from embeddings."""

    def __init__(self, embed_dim: int, pref_dim: int = 8, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = MLP(in_dim=embed_dim, hidden_dim=hidden_dim, out_dim=hidden_dim, num_layers=2, dropout=dropout)
        self.mu_head = nn.Linear(hidden_dim, pref_dim)
        self.logvar_head = nn.Linear(hidden_dim, pref_dim)

    def forward(self, agent_embeds: torch.Tensor) -> PreferencePosterior:
        """Args:
        agent_embeds: [B, A, E] including ego at index 0.
        """
        h = self.mlp(agent_embeds)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(min=-10.0, max=5.0)
        return PreferencePosterior(mu=mu, logvar=logvar)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Standard VAE reparameterization."""
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


class TrajectoryHead(nn.Module):
    """Predicts ego future trajectory.

    Supports unimodal (K=1) and multi-modal (K>1) prediction.

    Output:
      traj: [B, K, T, D]
      logits: [B, K]
    """

    def __init__(
        self,
        in_dim: int,
        num_poses: int,
        state_dim: int,
        num_modes: int = 1,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_poses = num_poses
        self.state_dim = state_dim
        self.num_modes = num_modes
        self.traj_mlp = MLP(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=num_modes * num_poses * state_dim, num_layers=3, dropout=dropout)
        self.logit_head = nn.Linear(in_dim, num_modes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args:
        x: [B, E]
        Returns:
        traj: [B,K,T,D]
        logits: [B,K]
        """
        B, E = x.shape
        traj = self.traj_mlp(x).view(B, self.num_modes, self.num_poses, self.state_dim)
        logits = self.logit_head(x)
        return traj, logits


class SimpleTokenTransformer(nn.Module):
    """A small Transformer encoder for token sets."""

    def __init__(
        self,
        embed_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        ff_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        ff_dim = ff_dim or embed_dim * 4
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Args:
        tokens: [B, N, E]
        key_padding_mask: [B, N] where True means pad (ignored)
        """
        return self.encoder(tokens, src_key_padding_mask=key_padding_mask)


class EBSTMEnergyHead(nn.Module):
    """Energy head for EB-STM.

    This is a simplified implementation:
    - It scores candidate next templates conditioned on (ego action embedding,
      ego preference, relevant agent preferences).

    To keep this implementation lightweight and easy to integrate, we represent
    each candidate template by a per-agent discrete state vector (conflict flag
    + relation). The energy head scores those states.

    Expected usage:
      energy = head(ego_ctx, cand_feat)  # [B, Kcand]

    where cand_feat are embeddings for each candidate structural edit.
    """

    def __init__(self, ctx_dim: int, cand_dim: int, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.mlp = MLP(in_dim=ctx_dim + cand_dim, hidden_dim=hidden_dim, out_dim=hidden_dim, num_layers=2, dropout=dropout)
        self.energy_head = nn.Linear(hidden_dim, 1)

    def forward(self, ctx: torch.Tensor, cand_feat: torch.Tensor) -> torch.Tensor:
        """Args:
        ctx: [B, C]
        cand_feat: [B, K, D]
        Returns:
        energies: [B, K]
        """
        B, K, D = cand_feat.shape
        ctx_rep = ctx.unsqueeze(1).expand(B, K, ctx.shape[-1])
        x = torch.cat([ctx_rep, cand_feat], dim=-1)
        h = self.mlp(x)
        e = self.energy_head(h).squeeze(-1)
        return e


def gaussian_kl_divergence(mu: torch.Tensor, logvar: torch.Tensor, prior_mu: torch.Tensor, prior_logvar: torch.Tensor) -> torch.Tensor:
    """KL(q||p) for diagonal Gaussians.

    Args:
        mu/logvar: posterior params [..., D]
        prior_mu/prior_logvar: prior params broadcastable to mu
    Returns:
        KL value reduced over last dim [...]
    """
    # KL = 0.5 * sum( log(sigma_p^2/sigma_q^2) + (sigma_q^2 + (mu_q-mu_p)^2)/sigma_p^2 - 1 )
    var = torch.exp(logvar)
    prior_var = torch.exp(prior_logvar)
    kl = 0.5 * (
        (prior_logvar - logvar) + (var + (mu - prior_mu).pow(2)) / prior_var - 1.0
    )
    return kl.sum(dim=-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Jensen-Shannon divergence between two categorical distributions.

    Args:
        p, q: [..., K], each row sums to 1.
    Returns:
        JS divergence [...]
    """
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    m = 0.5 * (p + q)
    kl_pm = (p * (p / m).log()).sum(dim=-1)
    kl_qm = (q * (q / m).log()).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


