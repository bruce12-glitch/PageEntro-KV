import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PageEntroKVGroupPooler(nn.Module):
    """Entropy-weighted GQA group pooling + page mapping.

    Entropy is computed on the sink-isolated distribution; the pooled
    output uses the RAW attention rows, so it remains a convex
    combination of probability vectors (the budget-preservation
    guarantee relies on this).
    """

    def __init__(self, num_query_heads=32, num_kv_heads=8,
                 block_size=16, tau_g=0.5, alpha=2.0,
                 sink_size=4):
        super().__init__()
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.group_size = num_query_heads // num_kv_heads
        self.block_size = block_size
        self.tau_g = tau_g
        self.alpha = alpha
        self.sink_size = sink_size

    def renyi_entropy(self, attn):
        # Log-space: H = logsumexp(a * ln p)/(1 - a),
        # so p**a cannot underflow (alpha >> 1).
        # The eps-guard acts only on an EMPTY power
        # sum (all-zero residual, App. C.11) and
        # never inside the power: sum(p) = 1 holds.
        eps = 1e-12
        attn = attn.float()
        if self.alpha == 1.0:
            return -torch.xlogy(attn, attn).sum(dim=-1)
        lse = torch.logsumexp(
            self.alpha * torch.log(attn), dim=-1)
        lse = torch.where(torch.isfinite(lse), lse,
                          lse.new_full((), math.log(eps)))
        return lse / (1.0 - self.alpha)

    @torch.inference_mode()
    def forward(self, attn_weights, num_retained_blocks):
        """[B, H_Q, T] -> bool mask [B, H_KV, num_blocks]."""
        Bsz, H_Q, T = attn_weights.shape
        sink_mask = torch.zeros(
            T, dtype=torch.bool, device=attn_weights.device)
        sink_mask[:min(self.sink_size, T)] = True
        attn_nonsink = attn_weights.masked_fill(
            sink_mask.unsqueeze(0).unsqueeze(0), 0.0)
        attn_nonsink = attn_nonsink / attn_nonsink.sum(
            dim=-1, keepdim=True).clamp(min=1e-12)
        ent = self.renyi_entropy(attn_nonsink)
        grouped = attn_weights.view(
            Bsz, self.num_kv_heads, self.group_size, T)
        ent_g = ent.view(Bsz, self.num_kv_heads,
                         self.group_size)
        weights = F.softmax(-ent_g / self.tau_g,
                            dim=-1).unsqueeze(-1)
        pooled = (weights * grouped).sum(dim=2)
        pad = (self.block_size - T % self.block_size) \
              % self.block_size
        if pad:
            pooled = F.pad(pooled, (0, pad))
        nb = pooled.shape[-1] // self.block_size
        pages = pooled.view(
            Bsz, self.num_kv_heads, nb,
            self.block_size).max(dim=-1).values
        # Deterministic tie-break: a STABLE sort keeps
        # the lowest page index first, so exactly
        # min(K, nb) pages are retained on any input.
        k = min(num_retained_blocks, nb)
        order = torch.sort(pages, dim=-1, descending=True,
                           stable=True).indices
        mask = torch.zeros_like(pages, dtype=torch.bool)
        mask.scatter_(-1, order[..., :k], True)
        return mask
