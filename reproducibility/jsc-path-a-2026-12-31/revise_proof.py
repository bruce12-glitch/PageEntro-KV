from pathlib import Path
import fitz, csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
ROMAN="/usr/share/fonts/opentype/urw-base35/NimbusRoman-Regular.otf"
MONO="/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Regular.otf"
SANS="/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf"
def txt(p,x,y,s,size=8.97,font="NR",ff=ROMAN,color=(0,0,0)):
    return p.insert_text((x,y),s,fontsize=size,fontname=font,fontfile=ff,color=color)
def redact(p,r,graphics=0):
    p.add_redact_annot(fitz.Rect(r),fill=(1,1,1),cross_out=False)
    p.apply_redactions(images=0,graphics=graphics,text=0)
def spans(p):
    return [s for b in p.get_text("dict")["blocks"] for l in b.get("lines",[]) for s in l["spans"]]
def plot(src,out, corrected=False):
    rows=list(csv.DictReader(open(src)))
    models=["Qwen2.5-7B","Llama-3.1-8B"]
    contrasts=["Mean","Entropy","Interaction"]
    labels=[f"{m}: {('Sharing, '+c.lower()) if c!='Interaction' else c}" for m in models for c in contrasts]
    colors=["#226c75","#993d14"]
    with matplotlib.rc_context({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','pdf.fonttype':42}):
        fig,ax=plt.subplots(figsize=(6.35,2.12))
        ax.axhline(2.5,color='#d5dadd',linewidth=.65,zorder=0)
        for j,m in enumerate(models):
            for i,c in enumerate(contrasts):
                y=5-j*3-i
                for sample,off,col,mark in [('Without TREC and LCC',.13,colors[j],'o'),('Corrected 15' if corrected else 'All 15',-.13,'#767676','s')]:
                    r=next(x for x in rows if x['model']==m and x['contrast']==c and x['sample']==sample)
                    d,l,h=[float(r[k]) for k in ['difference','lower_95','upper_95']]
                    ax.errorbar(d,y+off,xerr=[[d-l],[h-d]],fmt=mark,markersize=3.1,color=col,ecolor=col,capsize=2,elinewidth=.95,zorder=3)
        ax.axvline(0,color='#999999',linewidth=.75,linestyle=':',zorder=1)
        ax.set_yticks(range(5,-1,-1),labels=labels,fontsize=8.5)
        ax.set_ylim(-.52,5.6)
        ax.tick_params(axis='x',labelsize=8.3,pad=2)
        ax.tick_params(axis='y',length=0,pad=5)
        ax.set_xlabel('Paired score difference (points, 95% within-task bootstrap CI)',fontsize=8.2,labelpad=3)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#777777')
        fig.legend(handles=[Line2D([0],[0],marker='o',color=colors[0],label='Qwen (13 tasks)',markersize=3),
            Line2D([0],[0],marker='o',color=colors[1],label='Llama (13 tasks)',markersize=3),
            Line2D([0],[0],marker='s',color='#767676',label='Re-scored 15 tasks' if corrected else 'Original 15 tasks',markersize=3)],
            loc='lower center',bbox_to_anchor=(.57,.015),ncol=3,fontsize=8,frameon=False,handlelength=1.4,columnspacing=1.5)
        fig.subplots_adjust(left=.36,right=.98,bottom=.30,top=.98)
        fig.savefig(out,bbox_inches='tight',pad_inches=.08)
        plt.close(fig)
def main():
    out=BASE/"PageEntroKV_JSC_v2_revised-proof.pdf"
    fig=BASE/"fig3_legacy_sensitivity_padded.pdf"
    plot(BASE/"offline/summary.csv",fig)
    d=fitz.open(BASE/"reference/PageEntroKV_JSC_v2.pdf")
    # Fig. 1(c): preserve the omitted page identity; split slash around number.
    p=d[1]; redact(p,(421.8,110.5,440.2,127.4),2)
    edge=(.663,.278,.094); fill=(.988,.933,.906)
    p.draw_rect(fitz.Rect(422.825,111.637,439.266,126.377),color=edge,fill=fill,width=.897)
    p.draw_line((422.6,126.5),(428.0,121.7),color=edge,width=.80)
    p.draw_line((434.7,116.0),(439.5,111.4),color=edge,width=.80)
    txt(p,428.8,121.8,"3",7.97,"NS",SANS,edge)
    # Table 2 duplicate column header and values.
    p=d[6]
    for s in spans(p):
        if 215<s["bbox"][0]<223 and 490<s["bbox"][1]<541:
            redact(p,s["bbox"])
    # Figure 2 caption add explanation.
    txt(d[7],301.4,232.5,"Panel (a): last row only; 32-row UOR (2.078×) in Table 2.",7.9)
    # Figure 3 retain legacy data, new full-label plot.
    p=d[9]; redact(p,(82.0,72.0,531.0,193.8),2)
    f=fitz.open(fig); p.show_pdf_page(fitz.Rect(82.8,73.0,530.0,191.6),f,0,keep_proportion=True); f.close()
    # Table 4 note in available white space within section 4.3.
    p=d[8]
    txt(p,82.8,596.5,"Context-cap note. Qwen's independent-mean score is 48.91 at 16,384 tokens (Table 10) and",9.96)
    txt(p,82.8,608.5,"41.83 in the original 8,192-token run (Tables 4 and 12). Of 300 prompts, 177 reach the shorter cap,",9.96)
    txt(p,82.8,620.5,"consistent with context loss contributing to the gap.",9.96)
    # Appendix A duplicate hash; exact identities also documented in audit.
    p=d[14]
    txt(p,82.8,554.8,"Two NarrativeQA question IDs (7efd1cc4… and 67933dc1…) share a recorded input hash in each run.",9.45)
    # Task labels consistent across Table 10 and 12.
    for i in [15,16]:
        p=d[i]
        for s in spans(p):
            if s["font"]=="NimbusMonL-Regu" and s["text"] in ["gov report","multi news","multifieldqa en","passage count","passage retrieval en"]:
                redact(p,s["bbox"])
                txt(p,*s["origin"],s["text"].replace(" ","_"),s["size"],"NM",MONO)
    # Two em dashes, Ada caption note.
    for i in [16,17]:
        p=d[i]
        for s in spans(p):
            if s["text"]=="–" and ((i==16 and 140<s["bbox"][1]<163 and 430<s["bbox"][0]<439) or (i==17 and 590<s["bbox"][1]<603 and 400<s["bbox"][0]<413)):
                redact(p,s["bbox"])
                txt(p,s["origin"][0]-2.2,s["origin"][1],"—")
    txt(d[16],393.8,90.63,"Runner restricts Ada to Qwen2.",8.97)
    # Mark a proof; no final publication until clean metrics & actual source.
    for p in d:
        txt(p,82.8,765,"REVISION PROOF — SCORING CORRECTION PENDING; NOT FOR SUBMISSION",7.3,color=(.5,.15,.1))
    meta=d.metadata; meta["subject"]="Visual proof based on Dec 31 v2 PDF; original scores retained pending Path A; not a LaTeX rebuild."; d.set_metadata(meta)
    d.save(out,garbage=4,deflate=True)
    print(out)
if __name__=="__main__": main()
