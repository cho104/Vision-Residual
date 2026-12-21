"""Trained Model #1: Compact Cross-Attention Learned Latent-Space Residual Predictor f_theta
("Latent-Space RICO") operating over cached SigLIP2 region + DINOv2 saliency embeddings
and accumulated caption sentence embeddings.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        reg_tok: torch.Tensor,
        txt_tok: torch.Tensor,
        reg_key_pad_mask: torch.Tensor,
        txt_key_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Self-attention among image regions (contextualizing scene layout)
        q = self.norm1(reg_tok)
        sa_out, _ = self.self_attn(q, q, q, key_padding_mask=reg_key_pad_mask, need_weights=False)
        reg_tok = reg_tok + sa_out

        # Cross-attention from regions (Q) to explained caption sentences (K, V)
        q2 = self.norm2(reg_tok)
        ca_out, _ = self.cross_attn(
            q2, txt_tok, txt_tok, key_padding_mask=txt_key_pad_mask, need_weights=False
        )
        reg_tok = reg_tok + ca_out

        # FFN
        reg_tok = reg_tok + self.ffn(self.norm3(reg_tok))
        return reg_tok


class LatentResidualPredictor(nn.Module):
    """f_theta: predicts per-region omission probability p_m and missing latent direction z_hat_m."""

    def __init__(self, embed_dim: int = 1152, d_model: int = 512, n_heads: int = 8, n_layers: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        self.d_model = d_model

        # Region input: [v_m (embed_dim), bbox (4), saliency (1), area (1)]
        self.reg_proj = nn.Sequential(
            nn.Linear(embed_dim + 6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Text input: [u_l (embed_dim)]
        self.txt_proj = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Learnable null sentence token when S_kept is empty
        self.null_txt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.blocks = nn.ModuleList([CrossAttnBlock(d_model, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)

        # Dual heads: omission probability logit + missing visual latent reconstruction
        self.omit_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.recon_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embed_dim),
        )

    def forward(
        self,
        reg_embs: torch.Tensor,      # [B, M, D]
        reg_bboxes: torch.Tensor,    # [B, M, 4]
        reg_sal: torch.Tensor,       # [B, M]
        reg_mask: torch.Tensor,      # [B, M] bool (True = valid)
        txt_embs: torch.Tensor,      # [B, L, D]
        txt_mask: torch.Tensor,      # [B, L] bool (True = valid)
    ):
        B, M, _ = reg_embs.shape
        areas = ((reg_bboxes[..., 2] - reg_bboxes[..., 0]).clamp(min=0) *
                 (reg_bboxes[..., 3] - reg_bboxes[..., 1]).clamp(min=0)).unsqueeze(-1)
        reg_in = torch.cat([reg_embs, reg_bboxes, reg_sal.unsqueeze(-1), areas], dim=-1)
        h_reg = self.reg_proj(reg_in)

        # Ensure at least one valid text token via null token prepended
        h_txt_real = self.txt_proj(txt_embs)
        null_tok = self.null_txt.expand(B, 1, -1)
        h_txt = torch.cat([null_tok, h_txt_real], dim=1)  # [B, L+1, d_model]
        null_valid = torch.ones((B, 1), dtype=torch.bool, device=txt_mask.device)
        txt_valid = torch.cat([null_valid, txt_mask], dim=1)

        reg_pad = ~reg_mask
        txt_pad = ~txt_valid

        for blk in self.blocks:
            h_reg = blk(h_reg, h_txt, reg_pad, txt_pad)

        h_reg = self.out_norm(h_reg)
        omit_logits = self.omit_head(h_reg).squeeze(-1)  # [B, M]
        recon_z = F.normalize(self.recon_head(h_reg), dim=-1)  # [B, M, D]
        return omit_logits, recon_z

    @torch.no_grad()
    def score_regions(
        self,
        reg_embs: torch.Tensor,   # [M, D]
        reg_bboxes: torch.Tensor, # [M, 4]
        reg_sal: torch.Tensor,    # [M]
        sent_embs: torch.Tensor,  # [L, D] or None
    ) -> torch.Tensor:
        """Predict per-region residual importance r_m = w_m * sigmoid(omit_logit_m)."""
        M = reg_embs.shape[0]
        device = reg_embs.device
        reg_mask = torch.ones((1, M), dtype=torch.bool, device=device)
        if sent_embs is None or sent_embs.numel() == 0:
            txt_embs = torch.zeros((1, 1, self.embed_dim), device=device, dtype=reg_embs.dtype)
            txt_mask = torch.zeros((1, 1), dtype=torch.bool, device=device)
        else:
            txt_embs = sent_embs.unsqueeze(0)
            txt_mask = torch.ones((1, sent_embs.shape[0]), dtype=torch.bool, device=device)
        logits, _ = self.forward(
            reg_embs.unsqueeze(0),
            reg_bboxes.unsqueeze(0),
            reg_sal.unsqueeze(0),
            reg_mask,
            txt_embs,
            txt_mask,
        )
        probs = torch.sigmoid(logits.squeeze(0))
        # Blend saliency * predicted omission probability (plus small floor for exploration)
        return reg_sal.float() * probs.float()
