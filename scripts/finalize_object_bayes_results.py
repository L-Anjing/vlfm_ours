#!/usr/bin/env python3
"""Create a compact final bundle from completed trials only; no invented metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from compare_object_bayes_results import compare

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/bayesian_object_map'
p=argparse.ArgumentParser();p.add_argument('--label',default='object_v1');p.add_argument('--partial',action='store_true');p.add_argument('--retain',action='store_true');a=p.parse_args()
output=BASE/'comparison'/a.label/'final'
if output.exists():raise SystemExit('Final bundle exists; preserve it instead of overwriting')
conditions=[]
for name in ('normal','false_positive','false_negative','mixed_error'):
 inputs=BASE/'comparison'/a.label/name/'inputs.json'
 dirs=({m:Path(d) for m,d in json.loads(inputs.read_text()).items()} if inputs.exists()
       else {m:BASE/name/f'{a.label}_{m}' for m in ('baseline','shadow','active')})
 if set(dirs)!={'baseline','shadow','active'}:raise ValueError('Incomplete pair manifest')
 if all((d/'COMPLETED.json').exists() for d in dirs.values()):conditions.append((name,dirs))
 elif not a.partial:raise SystemExit(f'Incomplete {name}; use --partial to explicitly label partial results')
if not conditions:raise SystemExit('No completed comparisons')
output.mkdir(parents=True)
rows=[];paired_all={};injections={}
for name,dirs in conditions:
 paired_all[name]=compare(dirs,output/name)
 for mode,directory in dirs.items():
  summary=json.loads((output/name/'summary.json').read_text())[mode]
  rows.append({'condition':name,'mode':mode,**summary})
  source=directory/'error_injection_eval.jsonl'
  errors=[json.loads(l) for l in source.open()] if source.exists() else []
  injections[f'{name}/{mode}']={'attempted':len(errors),'retained_after_miss':sum(e.get('retained_after_extra_miss',True) for e in errors),
    'episodes':len({e['episode_id'] for e in errors}),'ground_truth_verified':False}
 active=dirs['active'];figures=BASE/'figures'/a.label/name
 subprocess.run([sys.executable,str(ROOT/'scripts/visualize_object_bayes.py'),str(active),'--output',str(figures)],check=True)
(output/'overview.json').write_text(json.dumps(rows,indent=2))
(output/'injection_summary.json').write_text(json.dumps(injections,indent=2))
text=['# Bayesian Object Map 实际配对结果','',f'完整条件数：{len(conditions)}/4。每条件每模式24个固定任务，6个场景。',
      '','|条件|模式|Success|SPL|平均步数|实际目标差异帧|概率目标撤销|','|---|---|---:|---:|---:|---:|---:|']
for r in rows:text.append(f'|{r["condition"]}|{r["mode"]}|{r["success_rate"]:.3f}|{r["spl"]:.4f}|{r["episode_steps"]:.1f}|{r["actual_goal_differences"]}|{r["goal_revocation_count"]}|')
text+=['','## 配对解释','']
for name,pairs in paired_all.items():
 gain=sum(not r['baseline_success'] and r['active_success'] for r in pairs)
 loss=sum(r['baseline_success'] and not r['active_success'] for r in pairs)
 changed=sum(not r['active_actions_identical'] for r in pairs)
 shadow=all(r['shadow_actions_identical'] for r in pairs)
 text.append(f'- {name}: shadow逐步一致={shadow}；active动作变化任务={changed}/24；成功挽回={gain}，成功退化={loss}。')
text+=['','以上为少量固定任务的观察差异，不代表统计显著性。独立语义核验见 comparison/semantic_verification，未知标签不计作误报。',
       '实际目标差异包含几何过滤/实例缓存和概率更新的共同影响；不能直接归功于负检测更新。若观察到收益，应以 Positive-only 消融进一步验证。',
       '视频仅作为真实日志回放插图，不能代替数值评价；选取视频的事件模式不参与评估集筛选。',
       '额外策略时延是跨运行的观测差值，包含日志/快照开销，未作因果隔离；视频编码在策略计时之后。']
(output/'RESULTS.md').write_text('\n'.join(text)+'\n')
(output/'status.json').write_text(json.dumps({'complete_conditions':[c for c,_ in conditions],
    'incomplete_conditions':[n for n in ('normal','false_positive','false_negative','mixed_error') if n not in [c for c,_ in conditions]],
    'unique_evaluation_tasks':24,'unique_regression_tasks':5,'partial':len(conditions)<4},indent=2))
if a.retain:subprocess.run([sys.executable,str(ROOT/'scripts/retain_object_bayes_artifacts.py'),'--apply'],check=True)
print(output/'RESULTS.md')
