"""Paper-sized figure from the frozen, completed reporting-voice analysis."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
r=json.loads((ROOT/'outputs/arr_m6_reporting_voice_full/full_results/analysis_results.json').read_text())
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':9,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(3.35,1.85))
for j,(m,c) in enumerate([('biasdetector','#24749b'),('daroberta','#b4612a'),('deberta','#438155')]):
 x=r[m]['primary'];mu=x['mean']*100;lo=x['ci95_lo']*100;hi=x['ci95_hi']*100
 ax.errorbar(mu,2-j,xerr=[[mu-lo],[hi-mu]],fmt='o',color=c,capsize=3,ms=4,lw=1.5)
ax.axvline(0,color='.5',ls='--',lw=.8);ax.set_yticks([2,1,0],['BD','DR','Deb']);ax.set_xticks([0,5,10,15,20]);ax.set_xlim(-.6,20.6);ax.set_ylim(-.55,2.55)
ax.set_xlabel('Extra absolute score change (percentage points)')
ax.spines[['top','right']].set_visible(False)
fig.tight_layout(pad=.4)
for ext in ['pdf','png']:
 fig.savefig(ROOT/f'overleaf_latex/reporting_voice_rewrites.{ext}',dpi=240)
