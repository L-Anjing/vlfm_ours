#!/usr/bin/env python3
"""Synthetic likelihood sequences; explicitly not Habitat performance evidence."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vlfm.bamos.object_hypothesis import ObjectHypothesis,ObjectBayesConfig

out=Path('results/bayesian_object_map/controlled_sequences');out.mkdir(parents=True,exist_ok=True)
cfg=ObjectBayesConfig()
cases={'A':[('POSITIVE',.8,.05)]*3,
       'B':[('POSITIVE',.8,.05),('NEGATIVE',.8,.05),('NEGATIVE',.8,.05),('NEGATIVE',.8,.05)],
       'C':[('POSITIVE',.8,.05),('UNOBSERVABLE',0,0),('NEGATIVE',.2,.0125),('POSITIVE',.8,.05)],
       'D':[('POSITIVE',.8,.05),('INVALID',0,0),('POSITIVE',.8,.05)]}
fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
result={}
for ax,(name,sequence) in zip(axes.ravel(),cases.items()):
 h=ObjectHypothesis(0,'synthetic',np.ones((3,4)),float(np.log(cfg.prior/(1-cfg.prior))))
 rows=[dict(event='PRE_DETECTION_PRIOR',probability=h.existence_probability,status=h.status)]
 for kind,pd,pf in sequence:
  if kind in ('POSITIVE','NEGATIVE'):h.update(kind=='POSITIVE',pd,pf,cfg)
  rows.append(dict(event=kind,PD=pd,PF=pf,probability=h.existence_probability,status=h.status))
 result[name]=rows
 ax.plot([r['probability'] for r in rows],'-o')
 for i,r in enumerate(rows):ax.annotate(r['status'],(i,r['probability']),fontsize=8)
 ax.axhline(cfg.tau_accept,color='green',linestyle='--');ax.axhline(cfg.tau_reject,color='red',linestyle='--')
 ax.set(title=f'Case {name} (synthetic)',ylim=(0,1),xlabel='observation',ylabel='P(existence)')
fig.savefig(out/'controlled_probability.png',dpi=150)
(out/'sequences.json').write_text(json.dumps({'synthetic':True,'parameters':cfg.__dict__,'cases':result},indent=2))
