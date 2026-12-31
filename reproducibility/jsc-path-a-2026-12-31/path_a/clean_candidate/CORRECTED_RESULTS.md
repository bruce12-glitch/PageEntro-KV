# Path A computational verification



320 affected outputs replayed; 0 old-score differences and 12 official-vs-replay-legacy score changes.

Official-score changes by model and task: {('Qwen/Qwen2.5-7B-Instruct', 'lcc'): 12}.

Legacy replay drift by model and task: {}.

No original raw text was available; matching legacy scores do not prove identical generated text. All input hashes, lengths, effective observation windows, retention and fallback counts matched.



## Corrected 15-task sharing contrasts

- Qwen2.5-7B, Mean: -1.270 [-2.401,-0.309]

- Qwen2.5-7B, Entropy: -0.185 [-1.446,+1.032]

- Qwen2.5-7B, Interaction: +1.085 [-0.506,+2.962]

- Llama-3.1-8B, Mean: +0.339 [-0.538,+1.313]

- Llama-3.1-8B, Entropy: -0.379 [-1.475,+0.624]

- Llama-3.1-8B, Interaction: -0.718 [-1.898,+0.332]



## Exact source replacement instructions

Section 4.3: Replace original-scoring discrepancy paragraph with: The 320 affected TREC/LCC outputs were regenerated using the original two L40S runners, cached immutable model and dataset snapshots, and verified identical recorded prompt hashes, lengths, observation windows, retention, and fallback counts. We applied the official LongBench TREC first-line/all-class scorer and LCC line filter frozen at commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e. The corrected 15-task results and unchanged exploratory 13-task exclusion are reported together using 50,000 paired within-task bootstrap draws (seed 20261228).

Replay validation: 320/320 previous legacy scores were exactly recovered; 12 values changed using the official scorer compared with regenerated legacy scoring.

Replace the subsequent numerical paragraph with the corrected contrast values above; state only effects whose CI excludes zero. Keep the 13-task sensitivity results explicitly distinguished from the corrected 15-task analysis.

Table 4: use table4_body.tex and label the 15-task columns Corrected 15 tasks. Caption: The 13-task sensitivity check excludes TREC/LCC, whereas the corrected 15-task results include the frozen-scorer rerun.

Figure 3: use fig3_corrected.pdf. Caption should describe colored 13-task bars and gray corrected 15-task bars, not dashed legacy bars.

Table 12: use table12_body.tex; change original 15-task mean wording to corrected 15-task mean. Keep asterisks for the sensitivity check only.

Section 4.3 cap note: Qwen independent mean is 48.91 at 16,384 tokens (Table 10) versus 41.65 at 8,192 (Tables 4, 12); 177 of 300 prompts reach the shorter cap. This is consistent with context loss contributing to the gap, but run protocol/scorer differences prevent a causal attribution.

Appendix A: replace the future rerun sentence with the actual frozen-scorer rerun protocol above. Add duplicate hash note from prior revision kit.

Section 5: remove Limitation 2 only after inspecting any replay legacy drift. Keep Limitation 5 and future availability wording until exact archival release actually exists; no permanent tag has been published.

Introduction: change 'excluding disputed TREC and LCC scorers' to 'excluding TREC and LCC as a sensitivity check'. Review other claims and captions against corrected intervals before submission.

Proof PDF in prior kit remains the independent visual proof; this folder's corrected results supersede only its legacy values until an actual source rebuild.

Raw predictions and token sequences are private; not included in the public-ready result bundle. The archive of raw outputs is retained separately on the local machine.
