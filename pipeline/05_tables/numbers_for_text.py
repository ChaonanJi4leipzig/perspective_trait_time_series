"""Assemble text-number rows from supplied summary tables; no upstream derivation."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from config import ROOT, BUILD, TABLES
from src.io import checked
paths = SimpleNamespace(SOURCES=ROOT/'text', DATA=BUILD)
CP2 = ROOT/'cp2'
FIELDS=['quantity','site/trait','value','unit','n','CI_low','CI_high','source_path','note']
def fold0_rows():
 """Copy the authorised aggregate export, preserving its decimal strings."""
 source='metrics.csv'
 with checked(ROOT/'data/fold0/source_chain/metrics.csv').open() as f:metrics=list(csv.DictReader(f))
 out=[]
 for trait in ['LAI','LMA','Chl','Car','EWT','N','C','NSC','Lignin','Fibre','Cellulose']:
  for model in ['NN','pixel_mean','pixel_seasonal_mean']:
   statistic='seed_mean' if model=='NN' else 'baseline'
   population='primary' if model=='NN' else model+'_defined'
   for metric in ['r2','nrmse_P95_P05']:
    matches=[r for r in metrics if (r['trait'],r['model'],r['population'],r['statistic'],r['metric'])==(trait,model,population,statistic,metric)]
    assert len(matches)==1
    r=matches[0]
    out.append(dict(quantity=f'fold0_{model}_{metric}',**{'site/trait':trait},value=r['estimate'],unit='dimensionless',n=r['n'],CI_low=r['ci_low'],CI_high=r['ci_high'],source_path='input/'+source,note=f'{statistic}; {population}; event-cluster bootstrap1000 seed20261111; historical-exposure caveat'))
    if metric=='r2' and model!='NN':coverage=r
   if model!='NN':
    primary=[r for r in metrics if (r['trait'],r['model'],r['population'],r['statistic'],r['metric'])==(trait,'NN','primary','seed_mean','r2')];assert len(primary)==1
    out.append(dict(quantity=f'fold0_{model}_coverage',**{'site/trait':trait},value=coverage['coverage'],unit='fraction',n=primary[0]['n'],CI_low='',CI_high='',source_path='input/'+source,note='fraction of primary NN observations with defined development history'))
 with checked(ROOT/'data/fold0/numbers_for_text_additions.csv').open() as f:expected=list(csv.DictReader(f))
 assert len(out)==88 and [{k:v for k,v in row.items() if k!='source_path'} for row in out]==[{k:v for k,v in row.items() if k!='source_path'} for row in expected]
 return out

def append_fold0(output):
 """Idempotently append aggregates without changing existing CP2/SI1 rows."""
 with (paths.DATA/'numbers_for_text.csv').open() as f:
  reader=csv.DictReader(f);assert reader.fieldnames==FIELDS;before=list(reader)
 additions=fold0_rows();old=[r for r in before if r['quantity'].startswith('fold0_')]
 assert not old or old==additions
 out=[r for r in before if not r['quantity'].startswith('fold0_')]+additions
 output.parent.mkdir(parents=True,exist_ok=True)
 with output.open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(out)
 print('Copied fold0 aggregates:',len(additions),'; total rows:',len(out))

def update_cp2(work, output):
 """Replace only rows derived from CP2/updated SI1; keep other text numbers."""
 import pandas as pd
 with (paths.DATA/'numbers_for_text.csv').open() as f:out=list(csv.DictReader(f))
 def frame(name):return pd.read_csv(work/name)
 receipt=json.loads((work/'SI1_counts_receipt.json').read_text())
 for key,value in receipt.items():
  matches=[r for r in out if r['quantity']=='SI1_'+key];assert len(matches)==1
  matches[0].update(value=str(value),source_path='updated/SI1_counts_receipt.json')
 for r in frame('seasonal_medians.csv').itertuples():
  # This descriptive statistic had no row in the old text-number export.
  matches=[x for x in out if x['quantity']=='Fig4_seasonal_median' and x['site/trait']==r.site+'/'+r.trait and x['note']==r.season]
  assert len(matches)<=1
  row=dict(quantity='Fig4_seasonal_median',**{'site/trait':r.site+'/'+r.trait},value=str(r.median),unit=r.unit,n=str(r.n),CI_low='',CI_high='',source_path='updated/seasonal_medians.csv',note=r.season)
  if matches:matches[0].update(row)
  else:out.append(row)
 output.parent.mkdir(parents=True,exist_ok=True)
 with output.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['quantity','site/trait','value','unit','n','CI_low','CI_high','source_path','note']);w.writeheader();w.writerows(out)
 print('Updated CP2 text numbers:',len(out))

def main():
 out=[]
 def rows(relative):
  with (paths.SOURCES/relative).open() as f:return list(csv.DictReader(f))
 def add(quantity,identity,value,unit='',n='',lo='',hi='',source='',note=''):
  out.append(dict(quantity=quantity,**{'site/trait':identity},value=value,unit=unit,n=n,CI_low=lo,CI_high=hi,source_path='input/'+source,note=note))
 source='Fig3a_metrics.csv'
 for r in rows(source):
  if r['model']=='NN':add(r['scope']+'_NN_'+r['metric'],r['trait'],r['mean'],'dimensionless',r['n'],source=source,note='5-seed mean; seed range is not a CI')
 source='Fig3a_pixel_baselines.csv'
 for r in rows(source):
  for metric in ['r2','nrmse_P95_P05','coverage']:add(r['model']+'_'+metric,r['trait'],r[metric],'fraction' if metric=='coverage' else 'dimensionless',r['n_defined'],source=source,note='temporal defined subset; coverage denominator='+r['n_full'])
 source='Fig3b_budget.csv'
 for r in rows(source):add('variance_recovered_'+r['level'],r['trait'],r['recovered'],'fraction',r['n_pixels'],r['recovered_low'],r['recovered_high'],source,'temporal;1000 site-cluster draws;5-seed mean predictions')
 source='SI3_variance_compression.csv'
 for r in rows(source):
  for key in ['qq_slope','SD_ratio']:add(key,r['site']+'/'+r['trait'],r[key],'dimensionless',r['n_pixels'],source=source,note=r['event_id'])
 source='render_receipt.json';r=json.loads((paths.SOURCES/source).read_text())
 for key in ['n_enmap','n_local_valid','n_pc_fill','n_s2_combined','median_enmap_per_site_year','median_s2_per_site_year']:add('SI1_'+key,'all sites',r[key],'count',source=source,note='local validity and PC catalogue cloud criteria differ')
 output = BUILD / 'numbers_for_text.csv'
 output.parent.mkdir(parents=True,exist_ok=True)
 with output.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['quantity','site/trait','value','unit','n','CI_low','CI_high','source_path','note']);w.writeheader();w.writerows(out)
 print('Copied numbers:',len(out))

if __name__ == '__main__':
 main()
 update_cp2(CP2, BUILD/'numbers_for_text.csv')
 append_fold0(BUILD/'numbers_for_text.csv')
 TABLES.mkdir(parents=True, exist_ok=True)
 (TABLES/'numbers_for_text.csv').write_bytes((BUILD/'numbers_for_text.csv').read_bytes())
