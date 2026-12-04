"""Replot publication figures from included source aggregate CSVs (no model training)."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'; FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
PREFIX='outputs__mug_gnn_real__'
def get(name): return pd.read_csv(DATA/name)
def late(name): return get(PREFIX+name.replace('/','__'))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,name):
 fig.tight_layout(); fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
def lines(name,x,series,xlabel,ylabel,log=False):
 fig,ax=plt.subplots(figsize=(6.6,3.6))
 for label,y in series: ax.plot(x,y,marker='o',label=label)
 ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.2);ax.legend(frameon=False)
 if log: ax.set_yscale('log')
 save(fig,name)
a=get('results__missing_edges_v1_summary.csv');a=a[a.split=='test']
lines('missing_edges',a.rate*100,[('Origin F1',a.f1),('Ancestor recall',a.ancestor_recall)],'Requested missing edges (%)','Score')
m=late('step152_final/final_model_summary.csv');m=m[m.subset=='ALL'];a=m[m.experiment=='EXP1'].set_index('model');b=m[m.experiment=='EXP2'].set_index('model').loc[a.index]
fig,ax=plt.subplots(figsize=(7,4));x=np.arange(len(a));ax.bar(x-.19,a.FirstExact,.38,yerr=a.FirstExact_seed_std,label='Event',capsize=2);ax.bar(x+.19,b.FirstExact,.38,yerr=b.FirstExact_seed_std,label='Joint OOD',capsize=2);ax.set_xticks(x,a.index.str.replace('_',' '),rotation=35,ha='right');ax.set_ylabel('FirstExact');ax.set_ylim(0,1.05);ax.legend(frameon=False);save(fig,'generalization')
for step,name,xcol in [(153,'scale','size'),(154,'complexity','density')]:
 d=late(f'step{step}/speedup_summary.csv');d=d[d.density==1] if step==153 else d[d['size']==200]
 cols=['EdgeGNN_4','EvidenceGRU','EvidenceGRU_Shared','EvidenceTransformer'];lines(name,d[xcol],[(k.replace('_',' '),d[k]) for k in cols],'Nodes' if step==153 else 'Fan-in','Total latency (ms)',True)
d=late('step155/final_tradeoff.csv');d=d[d['size']==200];lines('trained_speed',d.fan_in,[('EdgeGNN 4',d.GNN_ms),('Shared GRU',d.SharedGRU_ms)],'Fan-in','Total latency (ms)');lines('trained_accuracy',d.fan_in,[('EdgeGNN 4',d.GNN_FirstExact),('Shared GRU',d.GRU_FirstExact),('Symbolic reasoner',np.ones(len(d)))],'Fan-in','FirstExact')
st=get('step152_paired_statistical_results.csv');st=st[(st.experiment=='EXP1')&(st.metric=='first_exact')].copy();st['label']=st.model_a.str.replace('_',' ')+' vs '+st.model_b.str.replace('_',' ')+'\n'+st.subset.str.replace('_',' ')
fig,ax=plt.subplots(figsize=(7.3,4.6));mid=100*st.thread_macro_delta;lo=100*st.thread_bootstrap_ci_low;hi=100*st.thread_bootstrap_ci_high;y=np.arange(len(st));ax.errorbar(mid,y,xerr=[mid-lo,hi-mid],fmt='o',capsize=3);ax.axvline(0,color='gray',ls='--',lw=1);ax.set_yticks(y,st.label,fontsize=8);ax.invert_yaxis();ax.set_xlabel('Thread-balanced FirstExact difference (pp)');save(fig,'statistics')
print('Figures regenerated:',len(list(FIG.glob('*.pdf'))))


st=get('step152_paired_statistical_results.csv');st=st[(st.experiment=='EXP2')&(st.metric=='first_exact')].copy();st['label']=st.model_a.str.replace('_',' ')+' vs '+st.model_b.str.replace('_',' ')+'\n'+st.subset.str.replace('_',' ')
fig,ax=plt.subplots(figsize=(7.3,4.6));mid=100*st.thread_macro_delta;lo=100*st.thread_bootstrap_ci_low;hi=100*st.thread_bootstrap_ci_high;y=np.arange(len(st));ax.errorbar(mid,y,xerr=[mid-lo,hi-mid],fmt='o',capsize=3);ax.axvline(0,color='gray',ls='--',lw=1);ax.set_yticks(y,st.label,fontsize=8);ax.invert_yaxis();ax.set_xlabel('Thread-balanced FirstExact difference (pp)');save(fig,'statistics_ood')
ev=get('step152_event_level_results.csv');ev=ev[ev.subset=='ALL']; events=list(ev.event.unique());x=np.arange(len(events))
fig,axes=plt.subplots(2,1,figsize=(7.4,5.4),sharex=True,sharey=True)
for ax,exp,title in zip(axes,['EXP1','EXP2'],['Familiar template bank','Joint unseen type and template']):
    for shift,model in [(-.19,'EdgeGNN_4'),(.19,'EvidenceGRU')]:
        a=ev[(ev.experiment==exp)&(ev.model==model)].set_index('event').loc[events]; ax.bar(x+shift,a.FirstExact,.38,label=model.replace('_',' '))
    ax.set_ylim(0,1.08);ax.set_ylabel('FirstExact');ax.set_title(title,loc='left',fontsize=10);ax.grid(axis='y',alpha=.15)
axes[0].legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.17));axes[1].set_xticks(x,[v.replace('-',' ') for v in events],rotation=25,ha='right');save(fig,'event_breakdown')


# Core causal-information comparisons; use the same cases and fixed model for ablation.
a=late('step151/event/mean_metrics.csv'); b=late('step151/event_type_template_resume/mean_metrics.csv')
fig,axes=plt.subplots(1,2,figsize=(7.0,3.1),sharey=True)
for ax,d,title in zip(axes,[a,b],['EXP1: familiar language','EXP2: joint OOD']):
    q=d[d.subset=='CROSS_NEEDED'].set_index('model')
    x=np.arange(2); w=.36
    for shift,k,label in [(-w/2,'EdgeGNN_6','Full graph'),(w/2,'EdgeGNN_6_WrongGraph','References removed')]:
        ax.bar(x+shift,q.loc[k,['FirstExact','OriginSetExact']].to_numpy(dtype=float),w,label=label)
    ax.set_xticks(x,['FirstExact','SetExact']);ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.15);ax.set_ylim(0,1.12)
axes[0].set_ylabel('Exact match');axes[0].legend(frameon=False,fontsize=8);save(fig,'evidence_ablation')
p=late('step152_final/counterfactual_summary.csv');p=p[~p.model.isin(['SymbolicOracle'])];a=p[p.experiment=='EXP1'].set_index('model');b=p[p.experiment=='EXP2'].set_index('model').loc[a.index];x=np.arange(len(a));
fig,ax=plt.subplots(figsize=(7.4,3.6));ax.bar(x-.19,a.PairSetExact_mean,.38,yerr=a.PairSetExact_std,label='EXP1',capsize=2);ax.bar(x+.19,b.PairSetExact_mean,.38,yerr=b.PairSetExact_std,label='EXP2',capsize=2);ax.set_xticks(x,a.index.str.replace('_',' '),rotation=30,ha='right');ax.set_ylabel('PairSetExact');ax.set_ylim(0,1.1);ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);save(fig,'counterfactual')
print('All figures regenerated:',len(list(FIG.glob('*.pdf'))))
