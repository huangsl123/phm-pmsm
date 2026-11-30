#!/usr/bin/env python3
"""Validation-only local refinement for 1.0-to-1.5 kW CrossViT replay."""

from __future__ import annotations
import copy, hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn as nn

ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from _project_paths import RESULTS_DIR
from paper_revision_crossvit_full import (CONFIGS,adapt,atomic_json,balance_score,evaluate,
    load_power,plot_curves,seed_all,source_pretrain,state,worst_domain_accuracy)

RUN=RESULTS_DIR/'crossvit_hparam_search_20260828'
CANDIDATES=[{'lr':lr,'weight':weight} for lr in (2e-4,2.5e-4,3e-4,3.5e-4,4e-4)
            for weight in (.7,1.,1.3)]

def main():
    device=torch.device('cuda'); torch.set_float32_matmul_precision('high')
    source=load_power(RUN,'1.0kW',512,normalization='power_train_rms')
    target=load_power(RUN,'1.5kW',512,normalization='power_train_rms')
    args=SimpleNamespace(dim=192,heads=6,depth=3,dropout=.10,batch=48,
        pretrain_lr=3e-4,pretrain_epochs=90,pretrain_patience=20,
        adapt_lr=3e-4,adapt_epochs=55,adapt_patience=15)
    base,_=source_pretrain(source,42,device,args,
        RUN/'source_screen/fixedrms_dim192_depth3_drop010_lr3e4_1.0kW_seed42.pth')
    rows=[]
    for cfg in CANDIDATES:
        stem=f"1.0kW_to_1.5kW_replay_refine_lr{cfg['lr']:.1e}_w{cfg['weight']:g}_seed42".replace('-','m')
        jp=RUN/'refine_1p0_to_1p5/json'/f'{stem}.json'
        if jp.exists(): rows.append(json.loads(jp.read_text())); continue
        seed_all(42); teacher=copy.deepcopy(base).eval()
        for p in teacher.parameters(): p.requires_grad=False
        model=copy.deepcopy(base); CONFIGS['replay']['weight']=cfg['weight']; args.adapt_lr=cfg['lr']
        print('REFINE',stem,flush=True)
        history=adapt(model,teacher,source,target,'replay',device,args)
        criterion=nn.CrossEntropyLoss(label_smoothing=.05)
        sv=evaluate(model,source,'val',device,criterion)['accuracy']
        tv=evaluate(model,target,'val',device,criterion)['accuracy']
        mp=RUN/'refine_1p0_to_1p5/models'/f'{stem}.pth'; mp.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'model_state':state(model),'config':cfg,'epochs':55,'patience':15,
                    'direction':'1.0kW_to_1.5kW','validation_only':True},mp)
        row={**cfg,'source_val_accuracy':sv,'target_val_accuracy':tv,
             'balance_score':balance_score(sv,tv),'worst_domain_accuracy':worst_domain_accuracy(sv,tv),
             'checkpoint':str(mp),'checkpoint_sha256':hashlib.sha256(mp.read_bytes()).hexdigest()}
        atomic_json(jp,row); rows.append(row)
        plot_curves(history,RUN/'refine_1p0_to_1p5/curves'/f'{stem}.png',stem)
        atomic_json(RUN/'refine_1p0_to_1p5/partial.json',{'rows':rows})
        print(f"REFINE_VALIDATION S={sv:.2f} T={tv:.2f} WDA={row['worst_domain_accuracy']:.2f}",flush=True)
    winner=max(rows,key=lambda r:(r['worst_domain_accuracy'],r['balance_score']))
    atomic_json(RUN/'refine_1p0_to_1p5/winner.json',winner)
    print('REFINE_COMPLETE',json.dumps(winner),flush=True)

if __name__=='__main__': main()
