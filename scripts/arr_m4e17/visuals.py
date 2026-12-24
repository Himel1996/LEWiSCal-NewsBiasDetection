"""Generate paper visuals from existing attribution and intervention records.

No model inference or new attribution generation. Run at the repository root.
"""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_m4e17'
TEX = ROOT / 'overleaf_latex'


def source(name):
    p = ROOT/name
    if p.exists():
        return p
    aliases = {
        'outputs/arr_m2d/qualitative_examples.json':'caches/rq_visuals/qualitative_examples.json',
        'outputs/arr_m2b/medium_summary.csv':'caches/rq1_faithfulness/medium_summary.csv',
        'outputs/basil_shap/basil_shap_magnitude.csv':'caches/rq_visuals/basil_shap_magnitude.csv',
        'outputs/shap_samples.jsonl':'caches/shap_babe/shap_samples_biasdetector.jsonl',
        'outputs/shap_samples_daroberta.jsonl':'caches/shap_babe/shap_samples_daroberta.jsonl',
    }
    return ROOT/aliases[name]


def save(fig, name):
    fig.savefig(TEX/f'{name}.pdf',metadata={'CreationDate':None})
    fig.savefig(OUT/f'{name}.png',dpi=180)
    plt.close(fig)


def examples():
    records=json.loads(source('outputs/arr_m2d/qualitative_examples.json').read_text())
    selected=[next(r for r in records if r['role']==role) for role in ('high_faith_high_align','high_faith_poor_align')]
    fig=plt.figure(figsize=(7,2.55),dpi=120)
    original=plt.get_cmap('RdBu_r')(np.linspace(0,1,256))
    original[:,:3]=.38+.62*original[:,:3]
    cmap=ListedColormap(original)
    limit=max(abs(w['shap']) for r in selected for w in r['words'])
    norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    renderer=fig.canvas.get_renderer()
    # Text is positioned using measured font widths, preserving word order.
    for r,y,title in zip(selected,(.83,.37),('(a) Lexical evidence','(b) Informational evidence')):
        fig.text(.025,y+.09,f'{title}  |  BD: p(biased) = {r["prob_pos"]:.3f}',fontsize=9.5,weight='bold')
        x=.025
        for w in r['words']:
            probe=fig.text(0,0,w['token'],fontsize=9)
            width=probe.get_window_extent(renderer).width/fig.bbox.width
            probe.remove()
            if x+width>.975:
                x=.025;y-=.095
            rgba=cmap(norm(w['shap']))
            # A shared, linear color scale across both sentences.
            face=rgba[:3]
            fig.text(x,y,w['token'],fontsize=9,bbox=dict(facecolor=face,edgecolor='none',pad=1.4))
            n_gold=sum(max(0,min(w['end'],s['end'])-max(w['start'],s['start'])) for s in r['gold_spans'])
            if n_gold/(w['end']-w['start'])>=.5:
                fig.add_artist(Line2D([x,x+width],[y-.028,y-.028],transform=fig.transFigure,color='#217347',lw=1.8,zorder=10))
            x+=width+.011
        fig.text(.025,y-.075,f'Gold coverage: {100*r["gold_char_coverage"]:.1f}%    |    Mass in gold: {r["abs_mass"]:.3f}    |    Excess over random: {r["abs_minus_rand"]:+.3f}',fontsize=8)
    cax=fig.add_axes([.54,.12,.40,.035])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal')
    cb.set_ticks([-.5,0,.5]);cb.ax.tick_params(labelsize=7,pad=1)
    fig.text(.025,.10,'Green underline: BASIL gold evidence',fontsize=8,color='#217347')
    fig.text(.54,.02,'Signed SHAP: blue opposes / red supports biased',fontsize=7.5)
    save(fig,'contextual_shap')
    (OUT/'contextual_shap_records.json').write_text(json.dumps(selected,indent=2))


def masking():
    rows=list(csv.DictReader(source('outputs/arr_m2b/medium_summary.csv').open()))
    fig,axes=plt.subplots(1,2,figsize=(7,2.35),sharey=True)
    used=[]
    for ax,model,label in zip(axes,('biasdetector','daroberta'),('BD','DR')):
        for cond,name,color,marker,offset in [('C_abs','High |SHAP|','#a54726','o',-.045),('D_random','Random','#555555','s',0),('E_lowabs','Low |SHAP|','#296b9c','^',.045)]:
            sub=sorted([r for r in rows if r['model']==model and r['section']=='delta_prob' and r['stratum']=='ALL' and r['condition']==cond],key=lambda r:int(r['budget']))
            assert [int(r['budget']) for r in sub]==[1,2,3]
            used.extend(sub)
            m=np.array([float(r['mean_abs']) for r in sub]);lo=np.array([float(r['abs_ci95_lo']) for r in sub]);hi=np.array([float(r['abs_ci95_hi']) for r in sub])
            ax.errorbar(np.arange(1,4)+offset,m,yerr=[m-lo,hi-m],color=color,marker=marker,capsize=3,lw=1.3,ms=4,label=name)
        ax.set(title=label,xlabel='Words masked (k)',xticks=[1,2,3],xlim=(.8,3.2),ylim=(0,.45))
        ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Mean |ΔP(biased)|')
    axes[1].legend(loc='upper left',frameon=False,fontsize=8)
    fig.subplots_adjust(left=.09,right=.99,top=.87,bottom=.23,wspace=.13)
    save(fig,'masking_sensitivity')
    with (OUT/'masking_plot_values.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(used[0]));w.writeheader();w.writerows(used)


def distributions():
    data={}
    for model,path in [('BD','outputs/shap_samples.jsonl'),('DR','outputs/shap_samples_daroberta.jsonl')]:
        groups={c:[] for c in ('TP','FP','TN','FN')}
        for line in source(path).open():
            r=json.loads(line)
            c=('T' if r['gold']==r['pred'] else 'F')+('P' if r['pred'] else 'N')
            groups[c].append(statistics.mean(abs(w['shap']) for w in r['word_attribs']))
        data['BABE',model]=groups
    basil=list(csv.DictReader(source('outputs/basil_shap/basil_shap_magnitude.csv').open()))
    for model,key in [('BD','biasdetector'),('DR','daroberta')]:
        data['BASIL',model]={c:[float(r['mean_abs_shap']) for r in basil if r['model']==key and r['category']==c] for c in ('TP','FP','TN','FN')}
    fig,axes=plt.subplots(2,2,figsize=(7,4.7),sharey=True)
    summaries=[]
    for i,corpus in enumerate(('BABE','BASIL')):
        for j,model in enumerate(('BD','DR')):
            ax=axes[i,j];groups=data[corpus,model];vals=list(groups.values())
            boxes=ax.boxplot(vals,patch_artist=True,widths=.55,showfliers=True,medianprops=dict(color='black',lw=1.5),whiskerprops=dict(color='.35'),flierprops=dict(marker='.',ms=2,alpha=.45))
            for patch,color in zip(boxes['boxes'],('#a8cdbd','#e7b7ab','#aec9df','#dfcf99')):patch.set_facecolor(color)
            ax.scatter(range(1,5),[np.mean(v) for v in vals],marker='D',s=14,color='#8b2463',zorder=3)
            ax.set_xticks(range(1,5),[f'{c}\nn={len(v)}' for c,v in groups.items()])
            ax.set_title(f'{corpus} — {model}')
            ax.grid(axis='y',alpha=.18)
            if j==0:ax.set_ylabel('Per-sentence mean |SHAP|')
            for c,v in groups.items():summaries.append(dict(corpus=corpus,model=model,cell=c,n=len(v),median=np.median(v),mean=np.mean(v)))
    fig.legend(handles=[Line2D([0],[0],color='black',lw=1.5,label='Median'),Line2D([0],[0],color='#8b2463',marker='D',ls='none',ms=4,label='Mean')],loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.55,1.0))
    fig.subplots_adjust(left=.105,right=.99,top=.88,bottom=.11,hspace=.48,wspace=.18)
    save(fig,'attribution_distributions')
    with (OUT/'distribution_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    examples();masking();distributions()
    inputs=['outputs/arr_m2d/qualitative_examples.json','outputs/arr_m2b/medium_summary.csv','outputs/basil_shap/basil_shap_magnitude.csv','outputs/shap_samples.jsonl','outputs/shap_samples_daroberta.jsonl']
    (OUT/'source_hashes.json').write_text(json.dumps({s:hashlib.sha256(source(s).read_bytes()).hexdigest() for s in inputs},indent=2))
    print('Generated contextual_shap, masking_sensitivity and attribution_distributions from existing records.')


if __name__=='__main__':main()
