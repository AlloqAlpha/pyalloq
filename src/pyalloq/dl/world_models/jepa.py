from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from pyalloq.dl.layers.set_transformer import (
    ISAB,
    NormStyle,
    SetBlockType,
    SetTransformerBackbone,
    TemporalEncoderType,
)


def _expand_token_mask(
    mask: torch.Tensor | None,
    batch_size: int,
    n_tokens: int,
    device: torch.device,
) -> torch.Tensor | None:
    if mask is None:
        return None
    m_bool = mask.to(device=device, dtype=torch.bool)
    if m_bool.dim() == 1:
        m_bool = m_bool.unsqueeze(0).expand(batch_size, -1)
    if m_bool.shape[1] == n_tokens - 1:
        reg_true = torch.ones((batch_size, 1), device=device, dtype=torch.bool)
        return torch.cat([reg_true, m_bool], dim=1)
    return m_bool


class VICRegLoss(nn.Module):
    r"""
    Mask-Aware Variance-Invariance-Covariance Regularization (`VICReg`, Bardes et al., ICLR 2022)
    for Joint-Embedding Predictive Architectures (`MarketJEPA`):
        \mathcal{L}_{\text{VICReg}}(Z_{\text{pred}}, Z_{\text{tgt}}; M_t)
        = \lambda_{\text{inv}} \mathcal{L}_{\text{inv}}
          + \mu_{\text{var}} \mathcal{L}_{\text{var}}
          + \nu_{\text{cov}} \mathcal{L}_{\text{cov}}

    Crucially, invariance is evaluated strictly over active intersection tokens
    ``mask == True`` (plus ``[REGIME]`` at index 0), while variance and covariance
    penalties can also regularize ``z_context`` on ``context_mask`` so encoder
    representations remain non-collapsed even when horizon intersection masks shrink.
    """

    def __init__(
        self,
        sim_coeff: float = 25.0,
        std_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        gamma_target_std: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.sim_coeff = float(sim_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.gamma_target_std = float(gamma_target_std)
        self.eps = float(eps)

    def _variance_and_covariance_loss(
        self,
        z_active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes variance hinge loss and off-diagonal covariance penalty over ``M_act``
        active token embeddings of shape ``(M_act, d)``.
        """
        m_count, d = z_active.shape
        if m_count <= 1:
            zero = torch.tensor(0.0, device=z_active.device, dtype=z_active.dtype)
            return zero, zero

        z_centered = z_active - z_active.mean(dim=0, keepdim=True)
        std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + self.eps)
        var_loss = torch.mean(torch.relu(self.gamma_target_std - std))

        cov = (z_centered.T @ z_centered) / float(max(1, m_count - 1))
        eye = torch.eye(d, device=z_active.device, dtype=z_active.dtype)
        off_diag = cov * (1.0 - eye)
        cov_loss = off_diag.pow(2).sum() / float(d)
        return var_loss, cov_loss

    def regularize_tokens(
        self,
        z_tokens: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(var_loss, cov_loss)`` over active tokens in ``z_tokens`` ``(B, N+1, d)``."""
        B, n_tokens, d = z_tokens.shape
        token_mask = _expand_token_mask(mask, B, n_tokens, z_tokens.device)
        if token_mask is None:
            token_mask = torch.ones(
                (B, n_tokens), device=z_tokens.device, dtype=torch.bool
            )
        active = z_tokens.reshape(-1, d)[token_mask.reshape(-1)]
        return self._variance_and_covariance_loss(active)

    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        mask: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        z_context: torch.Tensor | None = None,
        include_var_cov: bool = True,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        z_pred : torch.Tensor
            Predicted latent representation of shape ``(B, N + 1, d)`` with ``[REGIME]`` at index 0.
        z_target : torch.Tensor
            Target EMA latent representation of shape ``(B, N + 1, d)`` with ``[REGIME]`` at index 0.
        mask : torch.Tensor, optional
            Invariance asset tradability mask of shape ``(B, N)`` or token mask ``(B, N + 1)``.
        context_mask : torch.Tensor, optional
            Context asset mask of shape ``(B, N)`` or ``(B, N + 1)`` used when regularizing
            ``z_context``. Defaults to ``mask``.
        z_context : torch.Tensor, optional
            Optional context encoder representation ``(B, N + 1, d)`` to include direct
            variance/covariance gradient pressure on ``f_theta``.
        include_var_cov : bool, default=True
            If ``False``, returns invariance MSE term ``sim_coeff * L_inv`` only.
        """
        B, n_tokens, d = z_pred.shape
        device = z_pred.device
        dtype = z_pred.dtype

        token_mask = _expand_token_mask(mask, B, n_tokens, device)
        if token_mask is None:
            token_mask = torch.ones((B, n_tokens), device=device, dtype=torch.bool)

        m_f = token_mask.unsqueeze(-1).to(dtype=dtype)
        active_count = token_mask.sum().clamp(min=1).to(dtype=dtype)

        # 1. Invariance (MSE) loss strictly over active intersection tokens
        diff_sq = ((z_pred - z_target) * m_f).pow(2).sum(dim=-1)
        sim_loss = diff_sq.sum() / active_count
        if not include_var_cov:
            return self.sim_coeff * sim_loss

        # 2. Variance & Covariance regularization strictly over active unmasked tokens
        flat_mask = token_mask.reshape(-1)
        pred_active = z_pred.reshape(-1, d)[flat_mask]
        var_pred, cov_pred = self._variance_and_covariance_loss(pred_active)

        if z_context is not None:
            ctx_tok_mask = _expand_token_mask(
                context_mask if context_mask is not None else mask,
                B,
                n_tokens,
                device,
            )
            if ctx_tok_mask is None:
                ctx_tok_mask = token_mask
            ctx_active = z_context.reshape(-1, d)[ctx_tok_mask.reshape(-1)]
            var_other, cov_other = self._variance_and_covariance_loss(ctx_active)
        else:
            tgt_active = z_target.reshape(-1, d)[flat_mask]
            var_other, cov_other = self._variance_and_covariance_loss(tgt_active)

        var_loss = 0.5 * (var_pred + var_other)
        cov_loss = 0.5 * (cov_pred + cov_other)

        return (
            self.sim_coeff * sim_loss
            + self.std_coeff * var_loss
            + self.cov_coeff * cov_loss
        )


class LatentPredictor(nn.Module):
    r"""
    Permutation-Equivariant Set Transformer Latent Predictor ``g_\phi(Z_t, k)`` for ``MarketJEPA``.

    Maps the context representation ``(B, N + 1, d)`` (where index 0 is ``[REGIME]`` and
    indices ``1..N`` are asset tokens) conditioned on forecast horizon ``k in {1..H}`` to
    predicted target representations ``(B, N + 1, d)`` in ``O(N m)`` time using an ``ISAB`` block.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_inds: int = 16,
        dropout: float = 0.1,
        max_horizon: int = 16,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.max_horizon = max(1, int(max_horizon))
        self.horizon_embed = nn.Embedding(self.max_horizon, self.embed_dim)
        nn.init.normal_(self.horizon_embed.weight, std=0.02)

        self.in_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
        )
        self.isab = ISAB(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            num_inds=num_inds,
            dropout=dropout,
            use_ssmax=True,
        )
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        z_tokens: torch.Tensor,
        mask: torch.Tensor | None = None,
        horizon: int | torch.Tensor = 1,
    ) -> torch.Tensor:
        B, n_tokens, _ = z_tokens.shape
        device = z_tokens.device
        dtype = z_tokens.dtype

        token_mask = _expand_token_mask(mask, B, n_tokens, device)

        if isinstance(horizon, torch.Tensor):
            h_idx = (horizon.to(device=device, dtype=torch.long) - 1).clamp(
                0, self.max_horizon - 1
            )
            if h_idx.dim() == 0:
                h_idx = h_idx.expand(B)
        else:
            h_val = max(0, min(self.max_horizon - 1, int(horizon) - 1))
            h_idx = torch.full((B,), h_val, device=device, dtype=torch.long)

        h_emb = self.horizon_embed(h_idx).to(dtype=dtype).unsqueeze(1)  # (B, 1, d)
        z_cond = z_tokens + h_emb
        if token_mask is not None:
            z_cond = z_cond * token_mask.unsqueeze(-1).to(dtype=dtype)

        h = self.in_proj(z_cond)
        z_att = self.isab(h, mask=token_mask, return_inducing=False)
        assert isinstance(z_att, torch.Tensor)
        out = z_tokens + self.out_proj(z_att)
        if token_mask is not None:
            out = out * token_mask.unsqueeze(-1).to(dtype=dtype)
        return out


class MarketJEPA(nn.Module):
    r"""
    Pillar 3 Joint-Embedding Predictive Architecture (`MarketJEPA`) powered by
    ``SetTransformerBackbone`` + ``PMA_1``.

    - **Context Encoder ``f_\theta``**: Stacked ``ISAB_m`` layers followed by ``PMA_1(Z)``
      prepended at token index 0, outputting ``(B, N + 1, d)`` where token 0 is the strictly
      permutation-invariant ``[REGIME]`` token and tokens ``1..N`` are 1D permutation-equivariant
      asset representations in ``O(N m)`` time.
    - **EMA Target Encoder ``f_\xi``**: Momentum-updated copy of ``f_\theta`` (no gradient flow).
    - **Multi-Horizon Latent Predictor ``g_\phi(Z_t, k)`` & Mask-Aware ``VICRegLoss``**: Predicts
      future target latent representations across horizons ``k in {1..H}``, evaluating invariance
      over ``mask_context & mask_target_k`` while regularizing variance/covariance on active tokens.
    """

    def __init__(
        self,
        n_features: int = 1,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_inds: int = 16,
        num_layers: int = 2,
        dropout: float = 0.1,
        ema_decay: float = 0.99,
        use_ssmax: bool = True,
        block_type: SetBlockType = "isab",
        temporal_type: TemporalEncoderType = "lstm",
        norm_style: NormStyle = "pre",
        directed_delay: bool = False,
        max_horizon: int = 16,
    ) -> None:
        super().__init__()
        self.n_features = int(max(1, n_features))
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_inds = int(num_inds)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.ema_decay = float(ema_decay)
        self.use_ssmax = bool(use_ssmax)
        self.block_type: SetBlockType = block_type
        self.temporal_type: TemporalEncoderType = temporal_type
        self.norm_style: NormStyle = norm_style
        self.directed_delay = bool(directed_delay)
        self.max_horizon = max(1, int(max_horizon))

        self.context_encoder = SetTransformerBackbone(
            n_features=self.n_features,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            num_inds=self.num_inds,
            num_layers=self.num_layers,
            dropout=self.dropout,
            use_ssmax=self.use_ssmax,
            block_type=block_type,
            temporal_type=temporal_type,
            norm_style=norm_style,
            directed_delay=directed_delay,
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad_(False)

        self.predictor = LatentPredictor(
            embed_dim=self.hidden_dim,
            num_heads=self.num_heads,
            num_inds=self.num_inds,
            dropout=self.dropout,
            max_horizon=self.max_horizon,
        )
        self.vicreg_loss = VICRegLoss()

    def config_dict(self) -> dict[str, Any]:
        """Return JSON-serializable architecture configuration dictionary."""
        return {
            "n_features": self.n_features,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "num_inds": self.num_inds,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "ema_decay": self.ema_decay,
            "use_ssmax": self.use_ssmax,
            "block_type": self.block_type,
            "temporal_type": self.temporal_type,
            "norm_style": self.norm_style,
            "directed_delay": self.directed_delay,
            "max_horizon": self.max_horizon,
        }

    @torch.no_grad()
    def update_target_ema(self, decay: float | None = None) -> None:
        """
        Updates the EMA target encoder weights ``xi <- tau * xi + (1 - tau) * theta``.
        """
        tau = float(decay if decay is not None else self.ema_decay)
        for p_ctx, p_tgt in zip(
            self.context_encoder.parameters(), self.target_encoder.parameters()
        ):
            p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=1.0 - tau)

    def encode_context(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Encodes market window ``x`` ``(B, L, N, F)`` into ``(B, N + 1, d)`` with the
        strictly permutation-invariant ``[REGIME]`` token at index 0 and equivariant
        asset tokens at indices ``1..N``.
        """
        z_assets, _, z_regime = self.context_encoder(
            x=x, mask=mask, attn_bias=attn_bias
        )
        return torch.cat([z_regime.unsqueeze(1), z_assets], dim=1)

    @torch.no_grad()
    def encode_target(
        self,
        x_target: torch.Tensor,
        mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Encodes future target window ``x_target`` ``(B, L, N, F)`` via the EMA target encoder
        into ``(B, N + 1, d)`` with ``[REGIME]`` at index 0.
        """
        z_assets, _, z_regime = self.target_encoder(
            x=x_target, mask=mask, attn_bias=attn_bias
        )
        return torch.cat([z_regime.unsqueeze(1), z_assets], dim=1)

    def predict_latent(
        self,
        z_context: torch.Tensor,
        horizon: int | torch.Tensor = 1,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict future latent representation ``Z_{t+k}`` conditioned on ``horizon``."""
        return self.predictor(z_tokens=z_context, mask=mask, horizon=horizon)

    def forward(
        self,
        x_context: torch.Tensor,
        mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass returning the context token tensor ``(B, N + 1, d)`` with ``[REGIME]``
        at index 0.
        """
        return self.encode_context(x=x_context, mask=mask, attn_bias=attn_bias)

    @staticmethod
    def _intersect_asset_masks(
        mask_ctx: torch.Tensor | None,
        mask_tgt: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if mask_ctx is not None and mask_tgt is not None:
            return mask_ctx.to(dtype=torch.bool) & mask_tgt.to(
                device=mask_ctx.device, dtype=torch.bool
            )
        return mask_ctx if mask_ctx is not None else mask_tgt

    def compute_jepa_loss(
        self,
        x_context: torch.Tensor,
        x_target: torch.Tensor,
        mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        horizon: int = 1,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Computes the self-supervised mask-aware VICReg predictive loss between predicted
        latent tokens ``g_phi(f_theta(x_context), k)`` and EMA target tokens ``f_xi(x_target)``.
        When ``target_mask`` differs from ``mask``, invariance is evaluated strictly over the
        intersection ``mask & target_mask`` while ``var``/``cov`` also regularize ``z_context``
        over ``mask``.
        """
        z_ctx = self.encode_context(x=x_context, mask=mask, attn_bias=attn_bias)
        z_pred = self.predictor(z_ctx, mask=mask, horizon=horizon)
        tgt_m = target_mask if target_mask is not None else mask
        with torch.no_grad():
            z_tgt = self.encode_target(
                x_target=x_target, mask=tgt_m, attn_bias=attn_bias
            )
        inter_m = self._intersect_asset_masks(mask, target_mask)
        return self.vicreg_loss(
            z_pred=z_pred,
            z_target=z_tgt,
            mask=inter_m,
            context_mask=mask,
            z_context=z_ctx,
        )

    def compute_multi_horizon_loss(
        self,
        x_context: torch.Tensor,
        x_targets: torch.Tensor | Sequence[torch.Tensor],
        horizons: Sequence[int] | None = None,
        mask: torch.Tensor | None = None,
        target_masks: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute multi-horizon JEPA + VICReg loss over ``H`` future target windows.

        Edge case safeguard: invariance MSE is computed strictly over active intersection
        tokens ``mask & target_mask_k`` (plus ``[REGIME]``), whereas encoder variance and
        covariance regularization runs on ``z_context`` over ``mask`` and averaged with
        predicted latents over the intersection mask.
        """
        if isinstance(x_targets, torch.Tensor):
            if x_targets.dim() == 4:
                targets_list = [x_targets]
            elif x_targets.dim() == 5:
                targets_list = [x_targets[:, i] for i in range(x_targets.shape[1])]
            else:
                raise ValueError(
                    f"Expected 4D or 5D x_targets tensor, got shape {tuple(x_targets.shape)}."
                )
        else:
            targets_list = list(x_targets)

        if not targets_list:
            raise ValueError("x_targets must contain at least one horizon target.")

        n_h = len(targets_list)
        horizon_vals = (
            list(horizons) if horizons is not None else list(range(1, n_h + 1))
        )
        if len(horizon_vals) != n_h:
            raise ValueError("Length of horizons must match number of target windows.")

        if target_masks is None:
            tmask_list: list[torch.Tensor | None] = [mask] * n_h
        elif isinstance(target_masks, torch.Tensor):
            if target_masks.dim() == 2:
                tmask_list = [target_masks] * n_h
            elif target_masks.dim() == 3:
                tmask_list = [target_masks[:, i] for i in range(target_masks.shape[1])]
            else:
                raise ValueError(
                    f"Expected 2D or 3D target_masks, got shape {tuple(target_masks.shape)}."
                )
        else:
            tmask_list = list(target_masks)

        z_ctx = self.encode_context(x=x_context, mask=mask, attn_bias=attn_bias)
        var_ctx, cov_ctx = self.vicreg_loss.regularize_tokens(z_ctx, mask=mask)

        total_inv = torch.tensor(0.0, device=z_ctx.device, dtype=z_ctx.dtype)
        total_var_pred = torch.tensor(0.0, device=z_ctx.device, dtype=z_ctx.dtype)
        total_cov_pred = torch.tensor(0.0, device=z_ctx.device, dtype=z_ctx.dtype)

        for k, x_tgt_k, tmask_k in zip(horizon_vals, targets_list, tmask_list):
            z_pred_k = self.predictor(z_ctx, mask=mask, horizon=int(k))
            eff_tgt_mask = tmask_k if tmask_k is not None else mask
            with torch.no_grad():
                z_tgt_k = self.encode_target(
                    x_target=x_tgt_k, mask=eff_tgt_mask, attn_bias=attn_bias
                )
            inter_m = self._intersect_asset_masks(mask, eff_tgt_mask)
            inv_k = self.vicreg_loss(
                z_pred=z_pred_k,
                z_target=z_tgt_k,
                mask=inter_m,
                include_var_cov=False,
            )
            vp_k, cp_k = self.vicreg_loss.regularize_tokens(z_pred_k, mask=inter_m)
            total_inv = total_inv + inv_k
            total_var_pred = total_var_pred + vp_k
            total_cov_pred = total_cov_pred + cp_k

        inv_mean = total_inv / float(n_h)
        var_mean = 0.5 * (var_ctx + total_var_pred / float(n_h))
        cov_mean = 0.5 * (cov_ctx + total_cov_pred / float(n_h))
        return (
            inv_mean
            + self.vicreg_loss.std_coeff * var_mean
            + self.vicreg_loss.cov_coeff * cov_mean
        )
