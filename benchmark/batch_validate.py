"""Validate the complete 45-run evaluation schedule release.

Exactly 30 synthetic schedules (one per independent DAG) plus 15 Pegasus
schedules (three fixed topologies x five seeds) are required.
Filenames must be <instance_stem>__seed<seed>.csv.
No policy, learned model, or solutions are included.
"""
from __future__ import annotations
import argparse,csv,math,re
from pathlib import Path
from .core import replay_schedule

REAL_SEEDS=(42,1042,2042,3042,4042)

def evaluation_plan(data_dir):
    entries=[]
    paths=sorted(Path(data_dir).glob('*.json'))
    if len(paths)!=33:raise RuntimeError('Expected exactly 33 dataset JSON files')
    for inst in paths:
        stem=inst.stem
        if stem.startswith('s1_') or stem.startswith('s2_') or stem.startswith('s3_'):
            group=stem.split('_',1)[0].upper()
            match=re.search(r'_rep(\d+)$',stem)
            if not match:raise RuntimeError('Synthetic instance is missing repeat index: '+stem)
            seeds=(42+1000*(int(match.group(1))-1),)
        else:
            if stem not in ('CyberShake_1000','Inspiral_1000','Montage_1000'):
                raise RuntimeError('Unexpected workflow: '+stem)
            group=stem.split('_')[0]
            seeds=REAL_SEEDS
        for seed in seeds:
            entries.append((inst,group,seed,f'{stem}__seed{seed}.csv'))
    if len(entries)!=45:raise RuntimeError(f'Expected 45 evaluations, got {len(entries)}')
    return entries

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--schedules',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-partial',action='store_true',help='For development ONLY; incomplete results cannot earn final research credit')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    plan=evaluation_plan(root/'data')
    expected={x[3] for x in plan}
    available={x.name for x in args.schedules.glob('*.csv')}
    if available-expected:raise RuntimeError('Unrecognized schedule filenames: '+str(sorted(available-expected)))
    missing=expected-available
    if missing and not args.allow_partial:
        raise RuntimeError(f'Missing {len(missing)} of 45 schedules. Examples: {sorted(missing)[:5]}')
    rows=[]
    for inst,group,seed,filename in plan:
        file=args.schedules/filename
        if not file.exists():continue
        metrics=replay_schedule(inst,root/'deadlines'/(inst.stem+'.csv'),file)
        for key,val in metrics.items():
            if isinstance(val,(int,float)) and not math.isfinite(val):
                raise RuntimeError(f'Nonfinite {key} on {filename}')
        rows.append({'instance':inst.stem,'group':group,'seed':seed,**metrics})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fields=['instance','group','seed','makespan_s','energy_j','cost_cents','sla_tardiness_s','assignments']
    with args.output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print(f'VALIDATED {len(rows)} / 45 full schedules; metrics written to {args.output}')
    if missing:print(f'DEVELOPMENT MODE: {len(missing)} evaluations absent; NOT a final submission')

if __name__=='__main__':main()
