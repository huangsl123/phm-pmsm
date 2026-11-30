#!/usr/bin/env python3
"""Two-seed final test for validation-locked expanded CrossViT settings."""

from __future__ import annotations
import copy,csv,hashlib,json,statistics,sys
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn as nn

ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from _project_paths import RESULTS_DIR
from paper_revision_crossvit_full import (CONFIGS,adapt,atomic_json,balance_score,evaluate,
    load_power,plot_confusions,plot_curves,seed_all,source_pretrain,state,worst_domain_accuracy)

SEARCH=RESULTS_DIR/'crossvit_hparam_search_20260828'
RUN=RESULTS_DIR/'crossvit_locked_final_20260828'
LOCKED={
 '1.0kW_to_3.0kW':{'method':'distill','lr':1e-4,'weight':.1,'temperature':4.,'epochs':35,'patience':10,
                    'validation_wda':83.39869281045752},
 '1.0kW_to_1.5kW':{'method':'replay','lr':2.5e-4,'weight':1.,'epochs':55,'patience':15,
                    'validation_wda':80.13071895424837},
 '1.5kW_to_3.0kW':{'method':'replay','lr':1e-4,'weight':4.,'epochs':35,'patience':10,
                    'validation_wda':82.87581699346406},
}

def source_path(power,seed):
 if seed==42 and power=='1.0kW':
  return SEARCH/'source_screen/fixedrms_dim192_depth3_drop010_lr3e4_1.0kW_seed42.pth'
 if seed==42 and power=='1.5kW':
  return SEARCH/'source_models/fixedrms_dim192_depth3_1.5kW_seed42.pth'
 return RUN/'source_models'/f'fixedrms_dim192_depth3_{power}_seed{seed}.pth'

def write_csv(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
 RUN.mkdir(parents=True,exist_ok=True); device=torch.device('cuda'); torch.set_float32_matmul_precision('high')
 data={p:load_power(RUN,p,512,normalization='power_train_rms') for p in ('1.0kW','1.5kW','3.0kW')}
 protocol={'test_access':'once after validation lock','seeds':[42,123],'locked':LOCKED,
  'architecture':{'dim':192,'heads':6,'depth':3,'dropout':.10},
  'data':{'normalization':'power_train_rms from training partition only','max_windows_per_class':512,
          'split':'70/20/10 before windowing; 8192-point guard bands'}}
 atomic_json(RUN/'protocol.json',protocol); rows=[]
 for direction,cfg in LOCKED.items():
  sp,tp=direction.split('_to_')
  for seed in (42,123):
   stem=f'{direction}_{cfg["method"]}_seed{seed}'
   jp=RUN/'json'/f'{stem}.json'
   if jp.exists(): rows.append(json.loads(jp.read_text())); print('SKIP',stem,flush=True); continue
   args=SimpleNamespace(dim=192,heads=6,depth=3,dropout=.10,batch=48,
    pretrain_lr=3e-4,pretrain_epochs=90,pretrain_patience=20,
    adapt_lr=cfg['lr'],adapt_epochs=cfg['epochs'],adapt_patience=cfg['patience'])
   base,h=source_pretrain(data[sp],seed,device,args,source_path(sp,seed))
   print(f'SOURCE_FINAL {sp} seed={seed} best_val={max(h["source_val_accuracy"]):.2f}',flush=True)
   seed_all(seed); teacher=copy.deepcopy(base).eval()
   for p in teacher.parameters(): p.requires_grad=False
   model=copy.deepcopy(base); CONFIGS[cfg['method']]['weight']=cfg['weight']
   if cfg['method']=='distill': CONFIGS['distill']['temperature']=cfg['temperature']
   history=adapt(model,teacher,data[sp],data[tp],cfg['method'],device,args)
   criterion=nn.CrossEntropyLoss(label_smoothing=.05)
   tests={d:evaluate(model,x,'test',device,criterion) for d,x in (('source',data[sp]),('target',data[tp]))}
   sa,ta=tests['source']['accuracy'],tests['target']['accuracy']
   mp=RUN/'models'/f'{stem}.pth'; mp.parent.mkdir(parents=True,exist_ok=True)
   torch.save({'model_state':state(model),'direction':direction,'method':cfg['method'],'seed':seed,
               'locked_config':cfg,'architecture':'CorrectedCrossViT dim192 depth3 heads6'},mp)
   row={'direction':direction,'method':cfg['method'],'seed':seed,'source_accuracy':sa,'target_accuracy':ta,
        'balance_score':balance_score(sa,ta),'worst_domain_accuracy':worst_domain_accuracy(sa,ta),
        'checkpoint':str(mp),'checkpoint_sha256':hashlib.sha256(mp.read_bytes()).hexdigest()}
   atomic_json(jp,row); rows.append(row)
   plot_curves(history,RUN/'visualizations/training_curves'/f'{stem}.png',stem)
   plot_confusions(tests,RUN/'visualizations/test_confusion'/f'{stem}.png',stem)
   atomic_json(RUN/'partial.json',{'rows':rows})
   print(f'FINAL_TEST {stem} S={sa:.2f} T={ta:.2f} BS={row["balance_score"]:.2f} WDA={row["worst_domain_accuracy"]:.2f}',flush=True)
 summary=[]
 for direction in LOCKED:
  selected=[r for r in rows if r['direction']==direction]
  item={'direction':direction,'method':selected[0]['method'],'n':len(selected)}
  for k in ('source_accuracy','target_accuracy','balance_score','worst_domain_accuracy'):
   vals=[r[k] for r in selected]; item[k+'_mean']=statistics.mean(vals); item[k+'_sd']=statistics.stdev(vals)
  summary.append(item)
 write_csv(RUN/'all_runs.csv',rows); write_csv(RUN/'aggregated_results.csv',summary)
 atomic_json(RUN/'summary.json',{'protocol':protocol,'runs':rows,'aggregated':summary})
 print('FINAL_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__': main()
