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
) -> tuple[torch.Tensor, torch.Tensor]:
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

    attn = attn_accum / float(W_obs)

    attn_ns = attn.clone()
    attn_ns[..., :min(sink_size, T)] = 0.0
    denom = attn_ns.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    attn_ns = attn_ns / denom
    h2_sink = -torch.log((attn_ns * attn_ns).sum(dim=-1) + 1e-12)

    weights = F.softmax(-h2_sink / tau_g, dim=-1).unsqueeze(-1)
    pooled = (weights * attn).sum(dim=2)
    if r > 1:
        low_var = h2_sink.var(dim=-1, unbiased=False) < var_eps
        if low_var.any():
            max_pooled = attn.max(dim=2).values
            pooled = torch.where(low_var.unsqueeze(-1), max_pooled, pooled)

    n_blocks = math.ceil(T / block_size)
    pad = n_blocks * block_size - T
    if pad > 0:
        pooled = F.pad(pooled, (0, pad), value=0.0)
    page_scores = pooled.view(Bsz, H_KV, n_blocks, block_size).max(dim=-1).values

    k_blocks = max(1, min(n_blocks, int(math.floor(keep_ratio * n_blocks))))
    topk_idx = torch.topk(page_scores, k=k_blocks, dim=-1, sorted=False).indices
    keep_mask = torch.zeros_like(page_scores, dtype=torch.bool)
    keep_mask.scatter_(-1, topk_idx, True)
    return keep_mask, h2_sink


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
