"""Public, policy-free event-driven DAG simulator and evaluator.

This module contains NO reinforcement-learning agent, optimizer, candidate
pruning method, reward model, or policy implementation. Its purpose is to
provide consistent environment transitions and physical evaluation.
"""
from __future__ import annotations

import csv
import copy
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

EPS = 1e-9


@dataclass(frozen=True)
class Task:
    id: str
    mi: float


@dataclass(frozen=True)
class VM:
    id: str
    layer: str
    mips: float
    active_w: float
    idle_w: float
    price_cent_per_s: float


class Workflow:
    """Parse the actual JSON schema. The original synthetic deadline_ms is
    intentionally ignored; benchmark deadlines are supplied separately.
    """
    def __init__(self, instance_file, deadline_file):
        self.path = Path(instance_file)
        d = json.loads(self.path.read_text(encoding="utf-8"))
        self.tasks = [Task(str(x['task_id']), float(x['mi'])) for x in d['tasks']]
        self.vms = [VM(str(v['vm_id']), str(v['layer']), float(v['mips']),
                       float(v['p_active_w']), float(v['p_idle_w']),
                       float(v['price_cent_per_s'])) for v in d['vms']]
        self.task_ids = [t.id for t in self.tasks]
        self.vm_ids = [v.id for v in self.vms]
        self.tindex = {x: i for i, x in enumerate(self.task_ids)}
        self.vindex = {x: i for i, x in enumerate(self.vm_ids)}
        self.scenario = str(d['scenario'])
        self.bandwidth = {str(k): float(v) for k, v in d['net_profile']['bw_mbps'].items()}
        self.parents = {t.id: [] for t in self.tasks}
        self.children = {t.id: [] for t in self.tasks}
        self.edge_kb = {}
        for edge in d['edges']:
            u, v, size = str(edge['src']), str(edge['dst']), float(edge['data_kb'])
            if (u, v) in self.edge_kb:
                raise ValueError('Duplicate directed edge: ' + str((u, v)))
            self.edge_kb[u, v] = size
            self.parents[v].append(u)
            self.children[u].append(v)
        with open(deadline_file, newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if not rows or set(r['task_id'] for r in rows) != set(self.task_ids) or len(rows) != len(self.tasks):
            raise ValueError(f'Deadline mismatch for {self.path.name}')
        self.deadlines = {r['task_id']: float(r['deadline_s']) for r in rows}
        self.validate()

    def validate(self):
        if len(self.tasks) == 0 or len(self.vms) == 0:
            raise ValueError('Empty tasks or VM collection')
        if len(self.tindex) != len(self.tasks) or len(self.vindex) != len(self.vms):
            raise ValueError('Duplicate task or VM identifiers')
        if not all(t.mi > 0 and math.isfinite(t.mi) for t in self.tasks):
            raise ValueError('Invalid task MI')
        if not all(v.mips > 0 and v.active_w >= v.idle_w >= 0 and
                   v.price_cent_per_s >= 0 for v in self.vms):
            raise ValueError('Invalid VM parameters')
        if not all(math.isfinite(x) and x > 0 for x in self.bandwidth.values()):
            raise ValueError('Invalid network bandwidth')
        for (u, v), size in self.edge_kb.items():
            if u not in self.tindex or v not in self.tindex or u == v or not math.isfinite(size) or size < 0:
                raise ValueError('Invalid DAG edge')
        indeg = {x: len(self.parents[x]) for x in self.task_ids}
        q = deque(x for x in self.task_ids if indeg[x] == 0)
        visited = 0
        while q:
            u = q.popleft(); visited += 1
            for v in self.children[u]:
                indeg[v] -= 1
                if indeg[v] == 0: q.append(v)
        if visited != len(self.tasks): raise ValueError('Cyclic DAG')
        if not all(math.isfinite(d) and d > 0 for d in self.deadlines.values()):
            raise ValueError('Nonpositive or invalid deadline')

    def transfer_s(self, parent_id: str, child_id: str, src_vm_id: str, dst_vm_id: str) -> float:
        if src_vm_id == dst_vm_id: return 0.0
        a = self.vms[self.vindex[src_vm_id]].layer
        b = self.vms[self.vindex[dst_vm_id]].layer
        link_type = 'fog_cloud' if a != b else a + '_' + b
        bw_mbps = self.bandwidth[link_type]
        return 8.0 * self.edge_kb[parent_id, child_id] / (1000.0 * bw_mbps)


class EventDrivenEnv:
    """Event-driven simulation. The caller supplies EVERY scheduling decision.

    No heuristic scores, learned rewards, or alternative-specific forecasts
    are implemented by the environment. Users may build them externally.
    """
    def __init__(self, workflow: Workflow):
        self.w = workflow
        self.reset()

    def reset(self):
        w = self.w
        self.time = 0.0
        self.scheduled = set()
        self.completed = set()
        self.available = {v.id: 0.0 for v in w.vms}
        self.busy = {v.id: 0.0 for v in w.vms}
        self.placement = {}
        self.start = {}
        self.finish = {}
        self.decisions = []
        self.done = False
        self._advance_if_needed()
        return self.observe()

    def fork(self):
        """Independent simulator clone for student-designed counterfactual evaluation.

        A fork does not select actions or predict future outcomes.  Its state
        contains only the current deterministic simulator state and static DAG.
        Students must account for any calls to fork.step() in evaluation costs.
        """
        return copy.deepcopy(self)

    def _update_completions(self):
        # All assigned tasks ending at the current event time complete together.
        for tid, f in self.finish.items():
            if tid not in self.completed and f <= self.time + EPS:
                self.completed.add(tid)

    def _advance_if_needed(self):
        while True:
            self._update_completions()
            if len(self.completed) == len(self.w.tasks):
                self.done = True
                return
            ready = [x for x in self.w.task_ids if x not in self.scheduled
                     and all(p in self.completed for p in self.w.parents[x])]
            free = [v.id for v in self.w.vms if self.available[v.id] <= self.time + EPS]
            if ready and free: return
            future = [f for tid, f in self.finish.items()
                      if tid not in self.completed and f > self.time + EPS]
            if not future:
                raise RuntimeError('Event deadlock: unfinished tasks but no future completions')
            self.time = min(future)

    def pair_projection(self, task_id, vm_id):
        if self.done: raise ValueError('Terminal environment')
        if task_id in self.scheduled or not all(p in self.completed for p in self.w.parents[task_id]):
            raise ValueError('Task is not ready')
        if self.available[vm_id] > self.time + EPS:
            raise ValueError('VM is not free')
        arrivals = [self.finish[parent] + self.w.transfer_s(parent, task_id, self.placement[parent], vm_id)
                    for parent in self.w.parents[task_id]]
        start = max(self.time, self.available[vm_id], max(arrivals, default=0.0))
        vm = self.w.vms[self.w.vindex[vm_id]]
        task = self.w.tasks[self.w.tindex[task_id]]
        duration = task.mi / vm.mips
        return {'task_id': task_id, 'vm_id': vm_id, 'est_s': start,
                'eft_s': start + duration, 'execution_s': duration,
                'active_energy_j': duration * vm.active_w,
                'cost_cents': duration * vm.price_cent_per_s,
                'immediate_tardiness_s': max(0.0, start + duration - self.w.deadlines[task_id])}

    def observe(self):
        w = self.w
        ready = [] if self.done else [t for t in w.task_ids if t not in self.scheduled
                    and all(p in self.completed for p in w.parents[t])]
        free = [] if self.done else [v for v in w.vm_ids if self.available[v] <= self.time + EPS]
        candidates = [self.pair_projection(t, v) for t in ready for v in free]
        return {'time_s': self.time, 'ready_tasks': ready, 'free_vms': free,
                'completed_count': len(self.completed), 'scheduled_count': len(self.scheduled),
                'candidates': candidates, 'done': self.done}

    def step(self, task_id, vm_id):
        # Deterministic environment transition. No reward or agent decisions.
        projection = self.pair_projection(task_id, vm_id)
        est, eft, duration = projection['est_s'], projection['eft_s'], projection['execution_s']
        self.scheduled.add(task_id)
        self.placement[task_id] = vm_id
        self.start[task_id] = est
        self.finish[task_id] = eft
        self.available[vm_id] = eft
        self.busy[vm_id] += duration
        self.decisions.append({'decision_order': len(self.decisions) + 1,
                               'event_s': self.time, 'task_id': task_id, 'vm_id': vm_id,
                               'start_s': est, 'finish_s': eft})
        self._advance_if_needed()
        return self.observe()

    def result(self):
        if not self.done or len(self.decisions) != len(self.w.tasks):
            raise ValueError('A complete valid schedule is required')
        m = max(self.finish.values())
        energy = sum(v.active_w * self.busy[v.id] + v.idle_w * (m - self.busy[v.id]) for v in self.w.vms)
        cost = sum(self.w.vms[self.w.vindex[self.placement[t]]].price_cent_per_s *
                   self.w.tasks[self.w.tindex[t]].mi /
                   self.w.vms[self.w.vindex[self.placement[t]]].mips for t in self.w.task_ids)
        late = sum(max(0.0, self.finish[t] - self.w.deadlines[t]) for t in self.w.task_ids)
        return {'makespan_s': m, 'energy_j': energy, 'cost_cents': cost,
                'sla_tardiness_s': late, 'assignments': len(self.decisions)}

    def write_schedule(self, csv_path):
        if not self.done: raise ValueError('Cannot export incomplete schedule')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['decision_order','event_s','task_id','vm_id','start_s','finish_s'])
            writer.writeheader(); writer.writerows(self.decisions)


def replay_schedule(instance_file, deadline_file, schedule_csv):
    """Independent deterministic replay; validates each action and every constraint."""
    env = EventDrivenEnv(Workflow(instance_file, deadline_file))
    with open(schedule_csv, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(env.w.tasks):
        raise ValueError('Schedule must contain exactly one row per task')
    for k, row in enumerate(rows, 1):
        if int(row['decision_order']) != k:
            raise ValueError(f'Unexpected decision_order at row {k}')
        current_event = env.time
        state = env.step(row['task_id'], row['vm_id'])
        record = env.decisions[-1]
        for key,expected in [('event_s',record['event_s']),('start_s',record['start_s']),('finish_s',record['finish_s'])]:
            if key in row and row[key] != '' and not math.isclose(float(row[key]),expected,rel_tol=1e-8,abs_tol=1e-6):
                raise ValueError(f'Incorrect {key} in row {k}')
    return env.result()
