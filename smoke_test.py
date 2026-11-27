"""Environment smoke test only. This is NOT a scheduling method or RL agent.

Usage: python smoke_test.py
"""
from pathlib import Path
from benchmark import Workflow, EventDrivenEnv, replay_schedule

root = Path(__file__).resolve().parent
example = 's1_big_tasks500_vms5_ccr1p0_rep1'
inst = Workflow(root / 'data' / (example + '.json'), root / 'deadlines' / (example + '.csv'))
env = EventDrivenEnv(inst)
first = env.observe()
assert len(first['candidates']) == len(first['ready_tasks']) * len(first['free_vms'])
assert first['candidates'], 'The initial feasible action set should not be empty'
print('Tasks:', len(inst.tasks), '| VMs:', len(inst.vms), '| Initial pairs:', len(first['candidates']))
# Pick the first candidate ONLY to check environment transitions.
# This does not define an optimization policy and is NOT a project solution.
while not env.done:
    pair = env.observe()['candidates'][0]
    env.step(pair['task_id'], pair['vm_id'])
print('Completed without errors. Measured metrics:', env.result())
# No schedule is included, exported or used as a suggested policy.
