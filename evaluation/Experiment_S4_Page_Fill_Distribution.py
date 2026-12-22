# ==============================================================================
# Experiment S4: Robust Page Fill Distribution Across Block Slots (B=16)
# ==============================================================================
import os, gc, math, torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

assert 'model' in globals() and 'tokenizer' in globals(), "Model and tokenizer required."

NUM_Q_HEADS = model.config.num_attention_heads
NUM_KV_HEADS = getattr(model.config, "num_key_value_heads", NUM_Q_HEADS)
GQA_R = NUM_Q_HEADS // NUM_KV_HEADS
NUM_LAYERS = model.config.num_hidden_layers
B_PAGE = 16
S_SINK = 4
TAU_G = 0.5
EPS = 1e-8

print(f"--- Running Robust S4 Page Fill Analysis (L={NUM_LAYERS}, r={GQA_R}, B={B_PAGE}) ---")

test_text = (
    "In autoregressive large language model serving, paging key-value caches eliminates external "
    "memory fragmentation by storing past states in discrete, non-contiguous physical blocks. "
    "Under grouped-query attention, sibling query heads share one physical key-value buffer. "
    "Evaluating dynamic eviction at the page granularity requires understanding how token importance "
    "mass is distributed across individual slot positions within retained physical page frames. "
    "If attention mass is distributed across multiple token positions within each retained block, "
    "block-level allocation avoids internal fragmentation while preserving critical contextual state. "
) * 10

tokens = tokenizer(test_text, return_tensors="pt", max_length=1536, truncation=True).to(model.device)
T = tokens.input_ids.shape[-1]
n_pages = T // B_PAGE
k_pages = max(2, int(n_pages * 0.20))

with torch.no_grad():
    out = model(tokens.input_ids, output_attentions=True)

slot_mass_records = []
sampled_layers = [NUM_LAYERS // 4, NUM_LAYERS // 2, (3 * NUM_LAYERS) // 4, NUM_LAYERS - 2]

for l in sampled_layers:
    # 1. Cast attention slice to FP32 to prevent FP16 underflow in entropy
    attn = out.attentions[l][0, :, -32:, :].mean(dim=1).float()  # [H_Q, T] in float32
    
    for g in range(NUM_KV_HEADS):
        g_attn = attn[g * GQA_R : (g + 1) * GQA_R]  # [r, T]
        
        # 2. Sink-isolated collision entropy in FP32
        non_sink = g_attn[:, S_SINK:]
        renorm = non_sink / non_sink.sum(dim=-1, keepdim=True).clamp_min(EPS)
        collision_prob = (renorm ** 2).sum(dim=-1).clamp_min(EPS)
        h2 = -torch.log(collision_prob)
        
        # 3. Numerically stable Boltzmann softmax
        w = torch.softmax(-h2 / TAU_G, dim=0)  # [r]
        pooled = torch.matmul(w, g_attn)       # [T] in float32
        
        # 4. Segment into physical page frames
        trimmed = pooled[:n_pages * B_PAGE].view(n_pages, B_PAGE)
        page_scores = trimmed.max(dim=-1).values
        top_page_indices = torch.topk(page_scores, min(k_pages, n_pages)).indices.tolist()
        
        for p_idx in top_page_indices:
            p_slice = trimmed[p_idx]
            p_sum = p_slice.sum().item()
            if p_sum > EPS:
                p_norm = (p_slice / p_sum).cpu().numpy()
                if np.all(np.isfinite(p_norm)):
                    slot_mass_records.append(p_norm)

del out
torch.cuda.empty_cache()

assert len(slot_mass_records) > 0, "No valid page slot records collected."

mean_slot_dist = np.mean(slot_mass_records, axis=0)
df_s4 = pd.DataFrame({"slot_offset": list(range(B_PAGE)), "relative_attention_share": mean_slot_dist})
df_s4.to_csv("experiment_s4_page_fill.csv", index=False)

print(f"Recorded {len(slot_mass_records)} retained physical page frames.")
print(f"Mean slot mass range: {mean_slot_dist.min()*100:.2f}% to {mean_slot_dist.max()*100:.2f}%")
print("Saved experiment_s4_page_fill.csv.")

# Render publication plot
plt.figure(figsize=(7.5, 4.0), dpi=300)
plt.bar(range(B_PAGE), mean_slot_dist * 100, color="#1f77b4", edgecolor="black", alpha=0.85, width=0.7)
plt.axhline(y=(100.0 / B_PAGE), color="#d62728", linestyle="--", linewidth=1.5, label=f"Uniform Slot Baseline ({100.0/B_PAGE:.2f}%)")

plt.title(f"Section 6.1 (S4): Mean Token Conviction Share across Page Slots ($B={B_PAGE}$)", fontsize=11, fontweight="bold")
plt.xlabel("Token Offset within Retained Physical Page Frame ($P_b$)", fontsize=10)
plt.ylabel("Relative Attention Mass (%)", fontsize=10)
plt.xticks(range(B_PAGE))

y_max = float(np.nanmax(mean_slot_dist * 100))
plt.ylim(0, max(y_max * 1.35, 10.0))
plt.legend(frameon=True, fontsize=9.5)
plt.tight_layout()

plt.savefig("figure_4_page_fill_distribution.png")
plt.savefig("figure_4_page_fill_distribution.pdf")
plt.show()
print("Saved figure_4_page_fill_distribution.png and figure_4_page_fill_distribution.pdf.")