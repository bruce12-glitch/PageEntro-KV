from pathlib import Path
import fitz
BASE=Path(__file__).parent
d=fitz.open(BASE/"PageEntroKV_JSC_v2_revised-proof.pdf")
def redact(p,r):
 p.add_redact_annot(fitz.Rect(r),fill=(1,1,1),cross_out=False)
 p.apply_redactions(images=0,graphics=0,text=0)
def txt(p,x,y,s,size=8.97, color=(0,0,0)):
 p.insert_text((x,y),s,fontsize=size,fontname="tiro",color=color)
def block(p,r,s,size=9.96):
 redact(p,r)
 rem=p.insert_textbox(fitz.Rect(r),s,fontsize=size,fontname="tiro",lineheight=1.15)
 if rem<0:raise RuntimeError((p.number,rem,s))
p=d[8]
block(p,(82.3,181.0,530.9,288.0),"First, Table 4 and Fig. 3 compare forced per-layer maximum-score sharing against independent per-group lists on 300 LongBench questions (15 tasks x 20, 1,200 rows per model, 8,192-token cap; 299 distinct input hashes in each run). Qwen2.5-7B realized 19.80% retention with no fallback; Llama-3.1-8B realized 19.78% retention with one fallback layer in entropy modes. We regenerated all 320 TREC and LCC outputs on L40S with the original methods and immutable cached snapshots. All 320 legacy scores matched exactly and the frozen official scorer changed 12 Qwen LCC scores. We report corrected 15-task results and an unchanged 13-task sensitivity analysis (excluding TREC and LCC), with 50,000 paired within-task bootstrap draws (seed 20261228).",9.3)
block(p,(82.3,293.3,530.9,412.0),"In the corrected 15-task comparison, the mean sharing contrast is negative on Qwen (-1.270 [-2.401,-0.309]) and positive on Llama (+0.339 [-0.538,+1.313]). Both entropy contrasts are negative but cross zero: Qwen -0.185 [-1.446,+1.032]; Llama -0.379 [-1.475,+0.624]. Both pooling-by-sharing interaction intervals include zero (Qwen +1.085 [-0.506,+2.962]; Llama -0.718 [-1.898,+0.332]). Excluding TREC and LCC reduces the Qwen mean-sharing penalty to -0.819 [-1.679,-0.051], and shifts entropy estimates slightly above zero on both models. This sensitivity check changes the task mix. We do not treat Qwen's narrow mean-pooling interval as a general cross-model effect or infer equivalence from intervals crossing zero.",9.6)
block(p,(82.3,421.8,530.9,465.0),"Table 4: Matched per-layer sharing contrast (shared maximum-score list minus independent per-group lists) at an 8,192-token cap (50,000 paired within-task bootstrap draws, seed 20261228). The exploratory 13-task sensitivity check (260 questions) excludes TREC and LCC; corrected 15-task results incorporate the frozen-scorer rerun (300 questions).",8.75)
redact(p,(386.8,474.6,490,485));txt(p,386.8,482.4,"Corrected 15 tasks (N = 300)",8.97)
for y,a,b,c in [(514.1,"41.651","40.381","-1.270 [-2.401,-0.309]"),(525.1,"41.297","41.111","-0.185 [-1.446,+1.032]"),(536.1,None,None,"+1.085 [-0.506,+2.962]")]:
 if a:
  redact(p,(359.9,y-7.4,386,y+2.3));txt(p,360.7,y,a)
  redact(p,(392.8,y-7.4,418.9,y+2.3));txt(p,393.4,y,b)
 redact(p,(425.5,y-7.4,519.4,y+2.5));txt(p,426.2,y,c,8.97)
block(p,(82.3,588.0,530.9,625.0),"Context-cap note. Qwen's independent-mean score is 48.91 at 16,384 tokens (Table 10) and 41.65 at the corrected 8,192-token run (Tables 4 and 12). Of 300 prompts, 177 reach the shorter cap, consistent with context loss contributing to the gap; this is not a controlled causal comparison.",9.6)
p=d[9];p.add_redact_annot(fitz.Rect(82,72,531,193.8),fill=(1,1,1),cross_out=False);p.apply_redactions(images=2,graphics=2,text=0)
f=fitz.open(BASE/"path_a/clean_candidate/fig3_corrected.pdf");p.show_pdf_page(fitz.Rect(82.8,73,530,191.6),f,0);f.close()
block(p,(82.3,196.5,530.9,229.0),"Figure 3: Two-family paired sharing contrasts and pooling-by-sharing interactions at an 8,192-token cap (50,000 paired bootstrap draws, seed 20261228). Colored bars show the 13-task sensitivity check; gray bars show the corrected 15-task evaluation. Both interaction intervals span zero.",8.6)
p=d[16]
block(p,(82.3,200.1,530.9,235.0),"Table 12 reports the complete 15-task breakdown for both Qwen2.5-7B and Llama-3.1-8B at the 8,192-token cap (1,200 rows per model), including the 13-task sensitivity mean (excluding lcc and trec) and the corrected 15-task mean.",9.2)
for y,values in [(357.0,["57.75","54.35","57.75","54.30"]),(504.5,["41.65","40.38","41.30","41.11"])]:
 for x,val in zip([248.7,280.0,308.7,337.5],values):
  redact(p,(x-.3,y-7.1,x+20.6,y+2.5));txt(p,x,y,val)
# Proof remains provisional: source changes and remaining archive limitation not implemented in TeX.
for p in d:
 redact(p,(82,755,530,773))
 txt(p,82.8,765,"REVISED DATA PROOF - SOURCE REBUILD AND ARCHIVE RELEASE PENDING; NOT FOR SUBMISSION",7.3,(.5,.15,.1))
d.save(BASE/"PageEntroKV-JSC-Corrected-Data-Proof.pdf",garbage=4,deflate=True)
print("Saved",len(d),"pages")


