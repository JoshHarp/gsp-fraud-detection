#!/usr/bin/env python3
"""Consolidate revised Sparkov experiments without retraining. Python 3.10+.
Run from the project root. Inputs are read-only; output is a new directory.
"""
import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, precision_recall_curve, roc_curve

METHODS = ['normalized','unnormalized','residual','gae_gat','gae_gcnii','gae_transformer','gae_pna']
NAMES = dict(zip(METHODS,['Normalized GSP','Unnormalized GSP','Residual GSP','GAT','GCNII','TransformerConv','PNA']))
SIZES = [50000,250000,1296675]
FRACTIONS = [.001,.005,.01,.05]
HASHES = ['graph_hash','feature_hash','train_hash','val_hash','test_hash']
STAGES = ['preprocessing_seconds','graph_seconds','training_seconds','scoring_seconds']
COLORS = dict(zip(METHODS,['#00796b','#66a61e','#009e73','#0072b2','#d55e00','#cc79a7','#e69f00']))

def locate(root, family, n):
    tags = {50000:['50k','50000'],250000:['250k','250000'],1296675:['train_only']}[n]
    paths = [root / f'{family}_{tag}' for tag in tags if (root / f'{family}_{tag}').is_dir()]
    if len(paths)!=1:
        raise ValueError(f'Expected exactly one {family} directory for {n}: {paths}; candidates {tags}')
    return paths[0]

def read(path):
    if not path.is_file(): raise FileNotFoundError(path)
    return pd.read_csv(path, float_precision='round_trip')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results_dir',type=Path,default=Path('results'))
    p.add_argument('--output_dir',type=Path,default=Path('sparkov_consolidated_results'))
    p.add_argument('--runtime_limits',nargs='+',type=float,default=[15,60,300,900,3600])
    a=p.parse_args()
    if a.output_dir.exists(): p.error('Output directory already exists; choose a new --output_dir to preserve prior results.')
    if any(not np.isfinite(t) or t<=0 for t in a.runtime_limits): p.error('Runtime limits must be positive and finite')
    rows=[]; budgets=[]; audit=[]; curves={}; reference={}
    def check(n,m,key,reported,computed):
        if isinstance(computed,(int,float,np.number)):
            ok=bool(np.isclose(float(reported),computed,rtol=1e-7,atol=1e-9,equal_nan=True))
        else: ok=bool(reported==computed)
        audit.append(dict(nodes=n,method=m,check=key,reported=reported,recomputed=computed,status='PASS' if ok else 'FAIL'))
    for n in SIZES:
        gsp=locate(a.results_dir,'gsp',n); gnn=locate(a.results_dir,'gnn',n)
        for m in METHODS:
            folder=gsp if not m.startswith('gae_') else gnn / f'{m[4:]}_seed42_latent32'
            metrics=read(folder/'metrics.csv'); b=read(folder/'budgets.csv')
            r=metrics.loc[metrics.method.eq(m)]
            b=b.loc[b.method.eq(m)].copy()
            if len(r)!=1 or len(b)!=4 or sorted(b.budget_fraction)!=FRACTIONS:
                raise ValueError(f'Unexpected metric/budget rows: {folder}, {m}')
            r=r.iloc[0].to_dict()
            sfile=folder/('scores.csv' if m.startswith('gae_') else f'scores_{m}.csv')
            s=read(sfile)
            if not {'node_id','label','score'}.issubset(s): raise ValueError(f'Bad score schema: {sfile}')
            ids=s.node_id.to_numpy(); y=s.label.to_numpy(); score=s.score.to_numpy(dtype=np.float32)
            if s.node_id.duplicated().any() or not np.isin(y,[0,1]).all() or not np.isfinite(ids).all() or not ((ids>=0)&(ids<n)&(ids==np.floor(ids))).all():
                raise ValueError(f'Invalid IDs or labels: {sfile}')
            valid=np.isfinite(score); pred=valid & (score>=np.float32(r['threshold']))
            check(n,m,'nodes',r['nodes'],n); check(n,m,'seed',r['seed'],42)
            check(n,m,'preprocessing_protocol',r['preprocessing_protocol'],'train_pool_only')
            if m.startswith('gae_'): check(n,m,'latent_dim',r['latent_dim'],32)
            check(n,m,'test_size',len(y),math.ceil(n/5))
            if n not in reference: reference[n]=(r.copy(),ids.copy(),y.copy())
            ref,ri,ry=reference[n]
            for h in HASHES+['directed_edges','features']:
                check(n,m,h,r[h],ref[h])
            check(n,m,'test_node_order_and_labels',str(True),str(np.array_equal(ids,ri) and np.array_equal(y,ry)))
            check(n,m,'pipeline_seconds',r['pipeline_seconds'],sum(r[k] for k in STAGES))
            calc=dict(test_roc_auc=roc_auc_score(y[valid],score[valid]),test_average_precision=average_precision_score(y[valid],score[valid]),test_f1=f1_score(y,pred,zero_division=0),test_precision=precision_score(y,pred,zero_division=0),test_recall=recall_score(y,pred,zero_division=0),test_coverage=valid.mean(),test_fraud=y.sum(),test_unscored_fraud=y[~valid].sum())
            for key,v in calc.items(): check(n,m,key,r[key],v)
            eligible=np.flatnonzero(valid); order=eligible[np.argsort(-score[eligible],kind='stable')]
            for _,br in b.iterrows():
                f=br.budget_fraction; k=max(1,math.ceil(f*len(y))); chosen=order[:k]; hits=int(y[chosen].sum())
                for key,v in dict(nodes=n,requested_k=k,investigated=len(chosen),fraud_found=hits,precision_at_k=hits/len(chosen) if len(chosen) else np.nan,recall_at_k=hits/y.sum()).items(): check(n,m,f'budget_{f:g}_{key}',br[key],v)
            pr,re,_=precision_recall_curve(y[valid],score[valid]); fp,tp,_=roc_curve(y[valid],score[valid]); curves[n,m]=(re,pr,fp,tp)
            r.update(test_size=len(y),test_prevalence=y.mean(),ap_lift=r['test_average_precision']/y.mean(),method_label=NAMES[m],family='GNN' if m.startswith('gae_') else 'GSP',source_metrics=str(folder/'metrics.csv'),source_scores=str(sfile))
            rows.append(r); b['method_label']=NAMES[m]; b['test_size']=len(y); b['test_fraud']=int(y.sum()); b['source_budgets']=str(folder/'budgets.csv'); budgets.append(b)
            print(f'Checked {n:,} {m}',flush=True)
    out=a.output_dir; out.mkdir(parents=True,exist_ok=False)
    audit=pd.DataFrame(audit); audit.to_csv(out/'verification_report.csv',index=False)
    if (audit.status=='FAIL').any():
        print(audit[audit.status=='FAIL'].to_string(index=False)); raise SystemExit('Verification failed. See verification_report.csv; summaries not generated.')
    m=pd.DataFrame(rows); b=pd.concat(budgets,ignore_index=True)
    m['training_seconds_per_epoch']=m.training_seconds/m.epochs_run
    m['graph_runtime_fraction']=m.graph_seconds/m.pipeline_seconds
    m['scoring_seconds_per_node']=m.scoring_seconds/m.scored_nodes
    baseline=m[m.method.eq('residual')].set_index('nodes').pipeline_seconds
    m['runtime_over_residual']=m.pipeline_seconds/m.nodes.map(baseline)
    m['runtime_reduction_using_residual']=1-m.nodes.map(baseline)/m.pipeline_seconds
    m.to_csv(out/'metrics_master.csv',index=False); b.to_csv(out/'budgets_master.csv',index=False)
    perf=['test_roc_auc','test_average_precision','test_f1','test_precision','test_recall','test_prevalence','ap_lift']
    comp=STAGES+['pipeline_seconds','epochs_run','training_seconds_per_epoch','scored_nodes','scoring_seconds_per_node','graph_runtime_fraction','runtime_over_residual','runtime_reduction_using_residual','cumulative_peak_rss_mb','gpu_peak_allocated_mb','device']
    m[['nodes','method','directed_edges']+perf+comp].to_csv(out/'scalability_summary.csv',index=False)
    m[['nodes','method']+comp].to_csv(out/'computational_summary.csv',index=False)
    joined=b.merge(m[['nodes','method','pipeline_seconds','cumulative_peak_rss_mb','gpu_peak_allocated_mb']],on=['nodes','method'],validate='many_to_one')
    winners=[]
    for (n,f),g in joined.groupby(['nodes','budget_fraction']):
        for limit in sorted(set(a.runtime_limits)):
            feasible=g[g.pipeline_seconds<=limit].sort_values(['fraud_found','pipeline_seconds','method'],ascending=[False,True,True])
            row=dict(nodes=n,budget_fraction=f,runtime_limit_seconds=limit,feasible_methods=len(feasible))
            if len(feasible): row.update(feasible.iloc[0][['method','fraud_found','precision_at_k','recall_at_k','pipeline_seconds']].to_dict())
            else: row['method']='NONE'
            winners.append(row)
    pd.DataFrame(winners).to_csv(out/'operational_constraints.csv',index=False)
    pareto=[]
    for n,g in m.groupby('nodes'):
        for _,r in g.iterrows():
            dominated=g[(g.pipeline_seconds<=r.pipeline_seconds)&(g.test_average_precision>=r.test_average_precision)&((g.pipeline_seconds<r.pipeline_seconds)|(g.test_average_precision>r.test_average_precision))]
            pareto.append(dict(nodes=n,method=r.method,pipeline_seconds=r.pipeline_seconds,test_average_precision=r.test_average_precision,pareto_optimal=dominated.empty,dominated_by=';'.join(dominated.method)))
    pd.DataFrame(pareto).to_csv(out/'pareto_frontier.csv',index=False)
    figdir=out/'figures'; figdir.mkdir()
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'pdf.fonttype':42})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(figdir/f'{name}.png',dpi=300,bbox_inches='tight'); fig.savefig(figdir/f'{name}.pdf',bbox_inches='tight'); plt.close(fig)
    def lines(df,x,y,xlabel,ylabel,name,logx=False,logy=False):
        fig,ax=plt.subplots(figsize=(7.4,4.5))
        for method in METHODS:
            g=df[df.method.eq(method)].sort_values(x); ax.plot(g[x],g[y],marker='o',label=NAMES[method],color=COLORS[method],linestyle='--' if not method.startswith('gae_') else '-')
        if logx: ax.set_xscale('log')
        if logy: ax.set_yscale('log')
        if x=='nodes': ax.set_xticks(SIZES, ['50k','250k','1.30M'])
        if x=='budget_fraction': ax.set_xticks(FRACTIONS,['0.1%','0.5%','1%','5%'])
        ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.2); ax.legend(fontsize=8,ncol=2); save(fig,name)
    for col,label in [('test_roc_auc','ROC-AUC'),('test_average_precision','Average precision'),('test_f1','F1'),('ap_lift','AP / fraud prevalence'),('pipeline_seconds','Pipeline runtime (s)'),('cumulative_peak_rss_mb','Peak parent-process RSS (MiB)')]:
        lines(m,'nodes',col,'Graph nodes',label,col,True,col=='pipeline_seconds')
    for n in SIZES:
        g=m[m.nodes.eq(n)]; bg=b[b.nodes.eq(n)]
        for col,label in [('precision_at_k','Precision@K'),('recall_at_k','Recall@K')]: lines(bg,'budget_fraction',col,'Investigation budget',label,f'{col}_{n}',True)
        fig,ax=plt.subplots(figsize=(7.4,4.5))
        for method in METHODS:
            r=g[g.method.eq(method)].iloc[0]; ax.scatter(r.pipeline_seconds,r.test_average_precision,color=COLORS[method],label=NAMES[method],s=55)
        ax.set_xscale('log'); ax.set(xlabel='Pipeline runtime (s, log scale)',ylabel='Average precision'); ax.legend(fontsize=8,ncol=2); ax.grid(alpha=.2); save(fig,f'ap_runtime_{n}')
        for kind in ['pr','roc']:
            fig,ax=plt.subplots(figsize=(7.4,4.5))
            for method in METHODS:
                re,pr,fp,tp=curves[n,method]; ax.plot(re if kind=='pr' else fp,pr if kind=='pr' else tp,label=NAMES[method],color=COLORS[method],linewidth=1.2)
            if kind=='pr': ax.axhline(g.test_prevalence.iloc[0],color='gray',linestyle=':',label='Fraud prevalence')
            else: ax.plot([0,1],[0,1],color='gray',linestyle=':')
            ax.set(xlabel='Recall' if kind=='pr' else 'False positive rate',ylabel='Precision' if kind=='pr' else 'True positive rate',xlim=(0,1),ylim=(0,1.02)); ax.legend(fontsize=8); save(fig,f'{kind}_curve_{n}')
        fig,ax=plt.subplots(figsize=(8,4.5)); bottom=np.zeros(len(g))
        for stage,color in zip(STAGES,['#999999','#56b4e9','#d55e00','#009e73']):
            v=g[stage].to_numpy(); ax.bar(g.method_label,v,bottom=bottom,label=stage.replace('_seconds','').replace('_',' '),color=color); bottom+=v
        ax.tick_params(axis='x',rotation=30); ax.set_ylabel('Pipeline runtime (s)'); ax.legend(fontsize=8); save(fig,f'runtime_components_{n}')
    (out/'README.txt').write_text('Sparkov revised experiments: 21 configurations, 84 budgets.\nVerification compares saved test scores and thresholds with reported metrics, and checks matching stored fingerprints and test IDs/labels. It does not reconstruct graphs, independently verify feature/train/validation hashes, or reproduce validation threshold selection. Scores restored to float32 to match original evaluation.\nOperational constraints: retrospective test-based selection, illustrative runtime limits, ties broken by runtime then method name. Pareto objective: maximize AP and minimize pipeline runtime.\nSingle seed; chronological prefixes; transductive graph; CPU GSP vs GPU GNN; training stage includes validation; scoring node counts differ; raw CSV loaded at every size; runtime excludes export/evaluation; parent-process RSS excludes workers and is not additive with GPU allocation. No repeated runtime estimates.\n')
    print(f'PASS: {len(audit)} checks; {len(m)} configurations; {len(b)} budget rows. Output: {out}')

if __name__=='__main__': main()
