import math
import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def is_global_attention_layer(model_config, layer_idx: int) -> bool:
    """Skip sliding-window local layers on hybrid architectures (e.g., Gemma-2)."""
    layer_types = getattr(model_config, "layer_types", None)
    if layer_types is not None:
        return layer_types[layer_idx] == "full_attention"
    if getattr(model_config, "model_type", "") == "gemma2":
        return (layer_idx % 2) == 1
    return True


def _compute_obs_attention(
    q_obs: torch.Tensor,
    k_cache: torch.Tensor,
    chunk_q: int = 64,
) -> torch.Tensor:
    Bsz, H_Q, W_obs, D = q_obs.shape
    _, H_KV, T, _ = k_cache.shape
    r = H_Q // H_KV
    scale = 1.0 / math.sqrt(D)

    attn_accum = torch.zeros((Bsz, H_KV, r, T), device=q_obs.device, dtype=torch.float32)
    q_grouped = q_obs.view(Bsz, H_KV, r, W_obs, D)
    k_pos = torch.arange(T, device=q_obs.device)

    for start in range(0, W_obs, chunk_q):
        end = min(start + chunk_q, W_obs)
        q_c = q_grouped[:, :, :, start:end, :]
        logits = torch.einsum("bgfwd,bgtd->bgfwt", q_c, k_cache).float() * scale

        q_pos = torch.arange(T - W_obs + start, T - W_obs + end, device=q_obs.device)
        logits.masked_fill_(k_pos[None, :] > q_pos[:, None], float("-inf"))

        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        attn_accum += probs.sum(dim=3)

    return attn_accum / float(W_obs)


def _pooled_to_keep_mask(
    pooled: torch.Tensor,
    T: int,
    keep_ratio: float,
    block_size: int = 16,
) -> torch.Tensor:
    Bsz, H_KV, _ = pooled.shape
    n_blocks = math.ceil(T / block_size)
    rem = T % block_size
    pad = (block_size - rem) % block_size
    if pad > 0:
        pooled = F.pad(pooled, (0, pad), value=0.0)
    page_scores = pooled.view(Bsz, H_KV, n_blocks, block_size).max(dim=-1).values

    k_blocks = max(1, min(n_blocks, int(math.floor(keep_ratio * n_blocks))))
    keep_mask = torch.zeros_like(page_scores, dtype=torch.bool)
    if k_blocks >= n_blocks:
        keep_mask.fill_(True)
    elif rem > 0:
        keep_mask[..., -1] = True
        if k_blocks > 1:
            topk_idx = torch.topk(page_scores[..., :-1], k=k_blocks - 1, dim=-1, sorted=False).indices
            keep_mask[..., :-1].scatter_(-1, topk_idx, True)
    else:
        topk_idx = torch.topk(page_scores, k=k_blocks, dim=-1, sorted=False).indices
        keep_mask.scatter_(-1, topk_idx, True)
    return keep_mask


def _pool_from_attn(
    attn: torch.Tensor,
    method: str,
    tau_g: float = 0.5,
    sink_size: int = 4,
    var_eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, r, T = attn.shape
    if method == "mean":
        h2 = -torch.log((attn * attn).sum(dim=-1) + 1e-12)
        return attn.mean(dim=2), h2
    if method == "max":
        h2 = -torch.log((attn * attn).sum(dim=-1) + 1e-12)
        return attn.max(dim=2).values, h2

    isolate_sink = (method == "page_entrokv")
    if isolate_sink and sink_size > 0:
        attn_ent = attn.clone()
        attn_ent[..., :min(sink_size, T)] = 0.0
        denom = attn_ent.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        attn_ent = attn_ent / denom
    else:
        attn_ent = attn
    h2 = -torch.log((attn_ent * attn_ent).sum(dim=-1) + 1e-12)

    weights = F.softmax(-h2 / tau_g, dim=-1).unsqueeze(-1)
    pooled = (weights * attn).sum(dim=2)
    if r > 1:
        low_var = h2.var(dim=-1, unbiased=False) < var_eps
        if low_var.any():
            max_pooled = attn.max(dim=2).values
            pooled = torch.where(low_var.unsqueeze(-1), max_pooled, pooled)
    return pooled, h2


@torch.inference_mode()
def chunked_page_entrokv_score(
    q_obs: torch.Tensor,    # [B, H_Q, W_obs, D]
    k_cache: torch.Tensor,  # [B, H_KV, T, D]
    keep_ratio: float,
    block_size: int = 16,
    tau_g: float = 0.5,
    sink_size: int = 4,
    chunk_q: int = 64,
    var_eps: float = 1e-4,
    isolate_sink: bool = True,
    pooling: str = "entropy",
) -> tuple[torch.Tensor, torch.Tensor]:
    T = k_cache.shape[2]
    attn = _compute_obs_attention(q_obs, k_cache, chunk_q=chunk_q)
    if pooling in {"mean", "max"}:
        method = pooling
    else:
        method = "page_entrokv" if isolate_sink else "raw_entrokv"
    pooled, h2 = _pool_from_attn(attn, method, tau_g=tau_g, sink_size=sink_size, var_eps=var_eps)
    keep_mask = _pooled_to_keep_mask(pooled, T, keep_ratio, block_size=block_size)
    return keep_mask, h2


@torch.inference_mode()
def chunked_multi_method_masks(
    q_obs: torch.Tensor,
    k_cache: torch.Tensor,
    keep_ratio: float,
    methods: list[str],
    block_size: int = 16,
    tau_g: float = 0.5,
    sink_size: int = 4,
    chunk_q: int = 64,
    var_eps: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Computes obs attention once and returns keep_mask per method."""
    T = k_cache.shape[2]
    attn = _compute_obs_attention(q_obs, k_cache, chunk_q=chunk_q)
    masks = {}
    for m in methods:
        pooled, _ = _pool_from_attn(attn, m, tau_g=tau_g, sink_size=sink_size, var_eps=var_eps)
        masks[m] = _pooled_to_keep_mask(pooled, T, keep_ratio, block_size=block_size)
    return masks


class PrefillQueryObserver:
    """Captures only the last W_obs post-RoPE queries during a single SDPA/FA2 prefill pass."""
    def __init__(self, model, w_obs: int = 64):
        self.model = model
        self.w_obs = w_obs
        self.q_obs_by_layer: dict[int, torch.Tensor] = {}
        self.handles = []

    def _make_hook(self, layer_idx: int):
        def hook(module, args, kwargs):
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            position_embeddings = kwargs.get("position_embeddings", None)
            if hidden_states is None or position_embeddings is None:
                return
            bsz, seq_len, _ = hidden_states.shape
            w = min(self.w_obs, seq_len)
            h_tail = hidden_states[:, -w:, :]

            head_dim = module.head_dim
            num_heads = module.config.num_attention_heads
            q_tail = module.q_proj(h_tail).view(bsz, w, num_heads, head_dim).transpose(1, 2)
            if hasattr(module, "q_norm"):
                q_tail = module.q_norm(q_tail)

            cos, sin = position_embeddings
            q_tail, _ = apply_rotary_pos_emb(q_tail, q_tail, cos[:, -w:, :], sin[:, -w:, :])
            self.q_obs_by_layer[layer_idx] = q_tail.detach()
        return hook

    def __enter__(self):
        self.q_obs_by_layer.clear()
        for idx, layer in enumerate(self.model.model.layers):
            if is_global_attention_layer(self.model.config, idx):
                self.handles.append(layer.self_attn.register_forward_pre_hook(self._make_hook(idx), with_kwargs=True))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()