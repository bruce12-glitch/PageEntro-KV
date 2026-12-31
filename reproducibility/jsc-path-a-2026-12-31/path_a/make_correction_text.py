from pathlib import Path
import csv,json,collections
from replay import read_jsonl
B=Path(__file__).resolve().parent
O=B/"clean_candidate"
def read(n):return list(csv.DictReader((O/n).open(encoding="utf8")))
def row(r):return " & ".join(r)+r" \\"
def num(x,d=3):return f"{float(x):.{d}f}"
def ci(r):return f"{float(r['difference']):+.3f} [{float(r['lower_95']):+.3f},{float(r['upper_95']):+.3f}]"
a=read("table4.csv");b=read("table12.csv")
mods=["Qwen2.5-7B","Llama-3.1-8B"]; labels=["Without TREC and LCC","Corrected 15"]
contrast=["Mean","Entropy","Interaction"]
look={(r["model"],r["sample"],r["contrast"]):r for r in a}
s=["% Replace Table 4 body (13-task and corrected 15-task columns, respectively)."]
for m in mods:
 for c in contrast:
  r1,r2=[look[(m,l,c)] for l in labels]
  vals=lambda r:[num(r["independent"]) if r["independent"] else r"\textemdash{}",num(r["shared"]) if r["shared"] else r"\textemdash{}",ci(r)]
  s.append(row([m+", "+c.lower()]+vals(r1)+vals(r2)))
(O/"table4_body.tex").write_text("\n".join(s)+"\n",encoding="utf8")
methods=["indep_mean","cons_mean_maxg","indep_pageentro","cons_pageentro_maxg"]
tasks=sorted({r["task"] for r in b if r["task"] not in labels})+labels
lookup={(r["model"],r["task"]):r for r in b}
s=["% Replace Table 12 body. Asterisks mark 13-task sensitivity exclusions."]
for t in tasks:
 label=(r"\texttt{"+t.replace("_",r"\_")+"}"+(" $^*$" if t in ("trec","lcc") else "")) if t not in labels else ("13-Task Mean (excl. *)" if t==labels[0] else "15-Task Mean (corrected)")
 s.append(row([label]+[num(lookup[(m,t)][k],2) for m in mods for k in methods]))
(O/"table12_body.tex").write_text("\n".join(s)+"\n",encoding="utf8")
raw=[r for n in ("qwen.private.jsonl","llama.private.jsonl") for r in read_jsonl(B/n)]
assert len(raw)==320
drifts=[r for r in raw if abs(r["legacy_score"]-r["replay_legacy_score"])>.0001]
changes=[r for r in raw if abs(r["official_score"]-r["replay_legacy_score"])>.0001]
counts=collections.Counter((r["model"],r["subset"]) for r in changes)
d=collections.Counter((r["model"],r["subset"]) for r in drifts)
lines=["# Path A computational verification","",f"320 affected outputs replayed; {len(drifts)} old-score differences and {len(changes)} official-vs-replay-legacy score changes.",
       f"Official-score changes by model and task: {dict(counts)}.",f"Legacy replay drift by model and task: {dict(d)}.",
       "No original raw text was available; matching legacy scores do not prove identical generated text. All input hashes, lengths, effective observation windows, retention and fallback counts matched.",
       "", "## Corrected 15-task sharing contrasts"]
for m in mods:
 for c in contrast: lines.append(f"- {m}, {c}: {ci(look[(m,labels[1],c)])}")
lines += ["","## Exact source replacement instructions",
 "Section 4.3: Replace original-scoring discrepancy paragraph with: The 320 affected TREC/LCC outputs were regenerated using the original two L40S runners, cached immutable model and dataset snapshots, and verified identical recorded prompt hashes, lengths, observation windows, retention, and fallback counts. We applied the official LongBench TREC first-line/all-class scorer and LCC line filter frozen at commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e. The corrected 15-task results and unchanged exploratory 13-task exclusion are reported together using 50,000 paired within-task bootstrap draws (seed 20261228).",
 f"Replay validation: {320-len(drifts)}/320 previous legacy scores were exactly recovered; {len(changes)} values changed using the official scorer compared with regenerated legacy scoring.",
 "Replace the subsequent numerical paragraph with the corrected contrast values above; state only effects whose CI excludes zero. Keep the 13-task sensitivity results explicitly distinguished from the corrected 15-task analysis.",
 "Table 4: use table4_body.tex and label the 15-task columns Corrected 15 tasks. Caption: The 13-task sensitivity check excludes TREC/LCC, whereas the corrected 15-task results include the frozen-scorer rerun.",
 "Figure 3: use fig3_corrected.pdf. Caption should describe colored 13-task bars and gray corrected 15-task bars, not dashed legacy bars.",
 "Table 12: use table12_body.tex; change original 15-task mean wording to corrected 15-task mean. Keep asterisks for the sensitivity check only.",
 f"Section 4.3 cap note: Qwen independent mean is 48.91 at 16,384 tokens (Table 10) versus {num(look[(mods[0],labels[1],'Mean')]['independent'],2)} at 8,192 (Tables 4, 12); 177 of 300 prompts reach the shorter cap. This is consistent with context loss contributing to the gap, but run protocol/scorer differences prevent a causal attribution.",
 "Appendix A: replace the future rerun sentence with the actual frozen-scorer rerun protocol above. Add duplicate hash note from prior revision kit.",
 "Section 5: remove Limitation 2 only after inspecting any replay legacy drift. Keep Limitation 5 and future availability wording until exact archival release actually exists; no permanent tag has been published.",
 "Introduction: change 'excluding disputed TREC and LCC scorers' to 'excluding TREC and LCC as a sensitivity check'. Review other claims and captions against corrected intervals before submission.",
 "Proof PDF in prior kit remains the independent visual proof; this folder's corrected results supersede only its legacy values until an actual source rebuild.",
 "Raw predictions and token sequences are private; not included in the public-ready result bundle. The archive of raw outputs is retained separately on the local machine."]
(O/"CORRECTED_RESULTS.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")
print("\n".join(lines[:10]))
