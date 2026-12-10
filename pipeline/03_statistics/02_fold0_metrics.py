"""Recompute fold-0 metrics from stored values, using the frozen scorer.

No inference or training is performed. The scores/aggregate bodies below are
copied verbatim from the one-time score_once.py; upstream baselines are already
columns in per_sample_predictions.parquet.
"""
import numpy as np
import pandas as pd
from config import ROOT, FOLD0, BUILD
from src.io import read_parquet
from src.metrics import _r2, _span

TRAITS = ['LMA (g/m²)', 'N content (mg/cm²)', 'LAI (m²/m²)', 'C content (mg/cm²)',
          'Chl content (μg/cm²)', 'EWT (mg/cm²)', 'Carotenoid content (μg/cm²)',
          'Lignin (mg/cm²)', 'Cellulose (mg/cm²)', 'Fiber (mg/cm²)', 'NSC (mg/cm²)']
RAW=['LMA','N','LAI','C','Chl','EWT','Car','Lignin','Cellulose','Fibre','NSC']
ORDER=['LAI','LMA','Chl','Car','EWT','N','C','NSC','Lignin','Fibre','Cellulose']

def formal_pooled_metrics(y,p):
    """Pure pooled-score calculation on stored predictions."""
    y,p=np.asarray(y,float),np.asarray(p,float)
    assert y.shape==p.shape and y.ndim==2
    if len(y)==0: return np.full((y.shape[1],3),np.nan)
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        return np.full((y.shape[1],3),np.nan)
    variance=np.var(y,axis=0); span=np.quantile(y,.95,axis=0)-np.quantile(y,.05,axis=0)
    mse=np.mean((y-p)**2,axis=0); rmse=np.sqrt(mse)
    with np.errstate(divide='ignore',invalid='ignore'):
        r2=1-mse/variance; nr=rmse/span
    r2[variance<=1e-12]=np.nan; nr[span<=1e-12]=np.nan
    return np.column_stack([r2,nr,rmse])

def scores(ref,pred):
 ref=np.asarray(ref,float);pred=np.asarray(pred,float)
 # Canonical formal scorer preserves its variance/span <=1e-12 undefined cases.
 out=formal_pooled_metrics(np.broadcast_to(ref[:,None],pred.shape),pred)[:,:2]
 if len(ref):
  den=float(((ref-ref.mean())**2).sum());errors=((pred-ref[:,None])**2).sum(0)
  for i in np.flatnonzero(np.isfinite(out[:,0])):assert np.isclose(out[i,0],_r2(float(errors[i]),den),atol=1e-12,rtol=1e-12)
 return out

def aggregate(d,j,model,mask,population,bootstrap=True):
 sub=d.loc[mask].copy();n=len(sub);trait=RAW[j];ref=sub['trait__'+TRAITS[j]].to_numpy(float)
 nn=sub[[f'NN_{seed}__{j}' for seed in range(42,47)]].to_numpy(float)
 ens=nn.mean(1);pred=nn if model=='NN' else sub[[f'{model}__{j}']].to_numpy(float)
 pred=np.column_stack([pred,ens]) if model=='NN' else pred
 point=scores(ref,pred) if n else np.full((6 if model=='NN' else 1,2),np.nan)
 estimands={'seed_mean':point[:5].mean(0),'ensemble_mean':point[5]} if model=='NN' else {'baseline':point[0]}
 boot={k:[] for k in estimands};seed_draws=[]
 events=sub.target_event_id.unique();locations={e:np.flatnonzero(sub.target_event_id.to_numpy()==e) for e in events};rng=np.random.default_rng(20261111)
 if n and bootstrap:
  for _ in range(1000):
   draw=rng.choice(events,size=len(events),replace=True);idx=np.concatenate([locations[e] for e in draw]);b=scores(ref[idx],pred[idx])
   if model=='NN':
    boot['seed_mean'].append(b[:5].mean(0));boot['ensemble_mean'].append(b[5]);seed_draws.append(b[:5])
   else:boot['baseline'].append(b[0])
 result=[];span=_span(ref);coverage=n/len(d)
 for stat,v in estimands.items():
  b=np.asarray(boot[stat]);
  for k,metric in enumerate(['r2','nrmse_P95_P05']):
   vals=b[:,k] if len(b) else np.array([]);vals=vals[np.isfinite(vals)];lo,hi=np.quantile(vals,[.025,.975]) if len(vals) else (np.nan,np.nan)
   result.append(dict(trait=trait,model=model,population=population,statistic=stat,seed=np.nan,metric=metric,estimate=v[k],ci_low=lo,ci_high=hi,n=n,n_events=len(events),n_sites=sub.site_id.nunique(),coverage=coverage,reference_p95_p5=span,n_boot_valid=len(vals)))
 if model=='NN':
  for si,(s,v) in enumerate(zip(range(42,47),point[:5])):
   for k,metric in enumerate(['r2','nrmse_P95_P05']):
    vals=np.asarray(seed_draws)[:,si,k] if len(seed_draws) else np.array([]);vals=vals[np.isfinite(vals)];lo,hi=np.quantile(vals,[.025,.975]) if len(vals) else (np.nan,np.nan)
    result.append(dict(trait=trait,model=model,population=population,statistic='per_seed',seed=s,metric=metric,estimate=v[k],ci_low=lo,ci_high=hi,n=n,n_events=len(events),n_sites=sub.site_id.nunique(),coverage=coverage,reference_p95_p5=span,n_boot_valid=len(vals)))
 return result


d = read_parquet(FOLD0 / 'source_chain/per_sample_predictions.parquet')
d = d.loc[d.primary].copy().reset_index(drop=True)
result=[]
for trait in ORDER:
    j=RAW.index(trait)
    result+=aggregate(d,j,'NN',np.ones(len(d),bool),'primary')
    for model in ['pixel_mean','pixel_seasonal_mean']:
        mask=np.isfinite(d[f'{model}__{j}'])
        result+=aggregate(d,j,model,mask,model+'_defined')
        result+=aggregate(d,j,'NN',mask,model+'_matched')
out=pd.DataFrame(result)
reference=read_parquet(FOLD0 / 'source_chain/metrics.parquet')
assert out.shape==reference.shape and out.columns.equals(reference.columns)
for col in out.columns:
    if pd.api.types.is_numeric_dtype(out[col]):
        assert np.allclose(out[col].to_numpy(float),reference[col].to_numpy(float),equal_nan=True,atol=1e-12,rtol=0),(col,np.nanmax(np.abs(out[col].to_numpy(float)-reference[col].to_numpy(float))))
    else:
        assert out[col].equals(reference[col]),col
BUILD.mkdir(parents=True, exist_ok=True)
out.to_parquet(BUILD / 'metrics_recomputed.parquet',index=False)
print('fold-0 aggregate rows:',len(out),'max absolute difference <=1e-12')
