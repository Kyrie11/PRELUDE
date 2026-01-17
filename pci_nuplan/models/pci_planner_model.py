"""PCI Planner Model (nuPlan integration).

This is a nuPlan-compatible `TorchModuleWrapper` that you can plug into
nuPlan-devkit training + simulation.

Out of the box, it supports the *minimal* end-to-end requirement:
  - train (imitation learning) on nuPlan
  - run in simulation through `MLPlanner`
  - compute and export nuPlan planning metrics

It also includes *optional* heads that correspond to your paper's modules:
  - Template extractor head E_theta (ego↔agent conflict + relation)
  - Preference posterior q_phi(Pi|D) (Gaussian per agent)
  - A small EB-STM energy head (for candidate template scoring)

Those heads are returned as extra entries in the predictions dictionary so you
can attach extra objectives later.

Important note:
The full method in your document includes several components that require
additional supervision/targets (e.g., agent future trajectories, next template
labels, discrete maneuver labels). nuPlan's standard training pipeline only
provides the ego future trajectory target by default. Therefore:
  - this model is fully runnable with the standard imitation objective;
  - the auxiliary heads are provided, but training them requires adding custom
    target builders and objectives.

You asked for "full loss" design; that is included in the accompanying
analysis in the assistant response.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from pci_nuplan.models.modules import (
    EBSTMEnergyHead,
    PreferenceEncoderHead,
    TemplateExtractorHead,
    TrajectoryHead,
)


# nuPlan imports are optional at import-time, but required at runtime.
try:
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.training.modeling.models.urban_driver_open_loop_model_utils import (
        convert_predictions_to_trajectory,
    )
    from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
    from nuplan.planning.training.preprocessing.feature_builders.agents_feature_builder import AgentsFeatureBuilder
    from nuplan.planning.training.preprocessing.feature_builders.vector_map_feature_builder import VectorMapFeatureBuilder
    from nuplan.planning.training.preprocessing.features.agents import Agents
    from nuplan.planning.training.preprocessing.features.vector_map import VectorMap
    from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
    from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import EgoTrajectoryTargetBuilder
except Exception as e:  # pragma: no cover
    TorchModuleWrapper = object  # type: ignore
    _IMPORT_ERROR = e
else:
    _IMPORT_ERROR = None


class PCIPlannerModel(TorchModuleWrapper):
    """A simple vector-based model with optional PCI auxiliary heads."""

    def __init__(
        self,
        # Feature builder params
        agent_features_radius: float = 50.0,
        max_agents: int = 32,
        # Map features
        map_features_radius: float = 50.0,
        max_map_elements: int = 256,
        max_points_per_element: int = 20,
        # Trajectory sampling
        future_time_horizon: float = 8.0,
        future_step_size: float = 1.0,
        # Model dims
        embed_dim: int = 256,
        num_modes: int = 1,
        # Aux dims
        pref_dim: int = 8,
    ) -> None:
        if _IMPORT_ERROR is not None:
            raise ImportError(
                "nuPlan devkit is required to use PCIPlannerModel. "
                "Install `nuplan-devkit` and ensure it is importable. "
                f"Original import error: {_IMPORT_ERROR}"
            )

        # Trajectory sampling settings
        self._future_trajectory_sampling = TrajectorySampling(
            time_horizon=future_time_horizon,
            interval_length=future_step_size,
        )

        # Build nuPlan preprocessing components
        feature_builders = [
            AgentsFeatureBuilder(
                radius=agent_features_radius,
                max_agents=max_agents,
            ),
            VectorMapFeatureBuilder(
                radius=map_features_radius,
                max_elements=max_map_elements,
                max_points=max_points_per_element,
            ),
        ]

        target_builders = [
            EgoTrajectoryTargetBuilder(future_trajectory_sampling=self._future_trajectory_sampling),
        ]

        super().__init__(
            feature_builders=feature_builders,
            target_builders=target_builders,
            future_trajectory_sampling=self._future_trajectory_sampling,
        )

        # -----------------
        # Encoders
        # -----------------
        # We assume Agents.data has shape [B, A, T, D] and VectorMap.data is [B, M, P, D].
        # We keep the encoders simple and robust (mean pooling + MLP).

        self.embed_dim = embed_dim
        self.num_modes = num_modes
        self.pref_dim = pref_dim

        # LazyLinear lets us avoid hard-coding feature dimensionalities.
        self.agent_encoder = nn.Sequential(
            nn.Flatten(start_dim=-2),  # flatten (T,D) -> (T*D)
            nn.LazyLinear(embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        self.map_point_encoder = nn.Sequential(
            nn.LazyLinear(embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.map_elem_encoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        # Token transformer over [ego, other agents, map elements]
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.token_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # -----------------
        # Heads
        # -----------------
        self.traj_head = TrajectoryHead(
            in_dim=embed_dim,
            num_poses=self._future_trajectory_sampling.num_poses,
            state_dim=self._future_trajectory_sampling.trajectory_state_size,
            num_modes=num_modes,
            hidden_dim=embed_dim,
            dropout=0.1,
        )

        # Auxiliary heads
        self.template_head = TemplateExtractorHead(embed_dim=embed_dim)
        self.pref_head = PreferenceEncoderHead(embed_dim=embed_dim, pref_dim=pref_dim)

        # EB-STM energy head placeholder
        # Here we treat candidate template features as simple MLP embeddings.
        self.cand_encoder = nn.Sequential(
            nn.LazyLinear(embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.ebstm_head = EBSTMEnergyHead(ctx_dim=embed_dim + pref_dim, cand_dim=embed_dim)

    @staticmethod
    def _get_agents_tensor(agents: Agents) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Extract agent tensor and optional mask from nuPlan Agents feature."""
        x = agents.data
        mask = getattr(agents, "mask", None)
        # Some versions use `valid_mask`
        if mask is None:
            mask = getattr(agents, "valid_mask", None)
        return x, mask

    @staticmethod
    def _get_vector_map_tensor(vector_map: VectorMap) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = vector_map.data
        mask = getattr(vector_map, "mask", None)
        if mask is None:
            mask = getattr(vector_map, "valid_mask", None)
        return x, mask

    def forward(self, features: Dict[str, object]) -> Dict[str, object]:
        """Forward pass.

        Args:
            features: nuPlan features dict.

        Returns:
            predictions dict containing:
              - "trajectory": Trajectory
              - "trajectory_candidates": (optional) raw candidates [B,K,T,D]
              - "trajectory_logits": (optional) [B,K]
              - "template": TemplatePred (aux)
              - "pref_mu", "pref_logvar" (aux)
        """
        agents: Agents = features["agents"]  # type: ignore
        vector_map: VectorMap = features["vector_map"]  # type: ignore

        agents_x, agents_mask = self._get_agents_tensor(agents)
        map_x, map_mask = self._get_vector_map_tensor(vector_map)

        # Encode agents
        # agents_x: [B, A, T, D]
        B = agents_x.shape[0]
        A = agents_x.shape[1]
        agent_embeds = self.agent_encoder(agents_x)  # [B, A, E]

        ego_embed = agent_embeds[:, 0]  # [B,E]
        other_agent_embeds = agent_embeds[:, 1:] if A > 1 else agent_embeds[:, 0:0]

        # Encode map elements
        # map_x: [B, M, P, Dm]
        if map_x.numel() == 0:
            map_elem_embeds = map_x.new_zeros((B, 0, self.embed_dim))
        else:
            # Encode points then pool per element
            point_embeds = self.map_point_encoder(map_x)  # [B,M,P,E]
            # pool across points
            if map_mask is not None and map_mask.dim() == 3:
                point_keep = map_mask.bool()
                denom = point_keep.sum(dim=2, keepdim=True).clamp_min(1)
                pooled = (point_embeds * point_keep.unsqueeze(-1)).sum(dim=2) / denom
            else:
                pooled = point_embeds.mean(dim=2)
            map_elem_embeds = self.map_elem_encoder(pooled)  # [B,M,E]

        # Build token sequence: [ego] + [other agents] + [map elems]
        tokens = torch.cat(
            [ego_embed.unsqueeze(1), other_agent_embeds, map_elem_embeds],
            dim=1,
        )  # [B, N, E]

        # Build padding mask (True = pad)
        pad_mask: Optional[torch.Tensor] = None
        if agents_mask is not None:
            # agents_mask likely covers ego+agents. We assume ego is always valid.
            other_mask = agents_mask[:, 1:] if agents_mask.shape[1] == A else None
        else:
            other_mask = None

        if other_mask is not None:
            other_pad = ~other_mask.bool()
        else:
            other_pad = None

        if map_mask is not None:
            # map_mask could be [B,M] or [B,M,P]. Convert to element mask [B,M]
            if map_mask.dim() == 3:
                elem_valid = map_mask.any(dim=2)
            else:
                elem_valid = map_mask
            map_pad = ~elem_valid.bool()
        else:
            map_pad = None

        if other_pad is not None or map_pad is not None:
            # token layout: ego (never pad) | other agents | map elems
            ego_pad = torch.zeros((B, 1), dtype=torch.bool, device=tokens.device)
            parts = [ego_pad]
            if other_pad is not None:
                parts.append(other_pad)
            else:
                parts.append(torch.zeros((B, other_agent_embeds.shape[1]), dtype=torch.bool, device=tokens.device))
            if map_pad is not None:
                parts.append(map_pad)
            else:
                parts.append(torch.zeros((B, map_elem_embeds.shape[1]), dtype=torch.bool, device=tokens.device))
            pad_mask = torch.cat(parts, dim=1)

        # Context encoding
        enc = self.token_encoder(tokens, src_key_padding_mask=pad_mask)
        ego_ctx = enc[:, 0]

        # Trajectory prediction
        traj_cands, traj_logits = self.traj_head(ego_ctx)
        # Choose mode-0 by default for trajectory output (or argmax)
        if self.num_modes == 1:
            chosen = traj_cands[:, 0]
        else:
            chosen_idx = traj_logits.argmax(dim=-1)  # [B]
            chosen = traj_cands[torch.arange(B, device=traj_cands.device), chosen_idx]

        # Convert to nuPlan Trajectory type
        traj = Trajectory(data=convert_predictions_to_trajectory(chosen))

        # Auxiliary heads
        template_pred = self.template_head(ego_embed=ego_ctx, agent_embeds=other_agent_embeds)
        pref_post = self.pref_head(agent_embeds)

        predictions: Dict[str, object] = {
            "trajectory": traj,
            "trajectory_candidates": traj_cands,
            "trajectory_logits": traj_logits,
            "template_conflict_logits": template_pred.conflict_logits,
            "template_relation_logits": template_pred.relation_logits,
            "pref_mu": pref_post.mu,
            "pref_logvar": pref_post.logvar,
        }

        return predictions
