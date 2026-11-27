import math
import numpy as np
from collections import deque
from benchmark.core import Workflow, EventDrivenEnv, EPS

class GraphFeatureExtractor:
    """Fast vectorized DAG & pair-level feature extractor for complete Cartesian evaluation."""
    def __init__(self, workflow: Workflow):
        self.w = workflow
        self.n_tasks = len(workflow.tasks)
        self.n_vms = len(workflow.vms)

        self.mips = np.array([v.mips for v in workflow.vms], dtype=np.float64)
        self.active_w = np.array([v.active_w for v in workflow.vms], dtype=np.float64)
        self.idle_w = np.array([v.idle_w for v in workflow.vms], dtype=np.float64)
        self.dyn_w = np.maximum(0.0, self.active_w - self.idle_w)
        self.price = np.array([v.price_cent_per_s for v in workflow.vms], dtype=np.float64)
        self.vm_is_fog = np.array([1.0 if v.layer == 'fog' else 0.0 for v in workflow.vms], dtype=np.float32)

        # Cost & dynamic energy efficiency per MI
        self.cost_per_mi = self.price / self.mips
        self.eng_per_mi = self.dyn_w / self.mips

        self.max_mips = float(np.max(self.mips))
        self.mean_mips = float(np.mean(self.mips))
        self.sum_idle_w = float(np.sum(self.idle_w))
        self.mean_bw = float(np.mean(list(workflow.bandwidth.values())))

        self.mi = np.array([t.mi for t in workflow.tasks], dtype=np.float64)
        self.deadlines_arr = np.array([workflow.deadlines[t.id] for t in workflow.tasks], dtype=np.float64)
        self.in_deg = np.array([len(workflow.parents[t.id]) for t in workflow.tasks], dtype=np.float64)
        self.out_deg = np.array([len(workflow.children[t.id]) for t in workflow.tasks], dtype=np.float64)

        self.data_in = np.zeros(self.n_tasks, dtype=np.float64)
        self.data_out = np.zeros(self.n_tasks, dtype=np.float64)
        for (u, v), kb in workflow.edge_kb.items():
            ui = workflow.tindex[u]
            vi = workflow.tindex[v]
            self.data_out[ui] += kb
            self.data_in[vi] += kb

        self.topo_order = self._topological_sort()
        self.level = self._compute_levels()
        self.upward_rank = self._compute_upward_rank()
        self.crit_depth = self._compute_critical_depth()
        self.remaining_work = self._compute_remaining_subgraph_work()
        self.R_M, self.R_E, self.R_C, self.R_L = self._compute_scales()

        self.max_rank = max(float(np.max(self.upward_rank)), EPS)
        self.max_lvl = max(float(np.max(self.level)), 1.0)
        self.max_mi = max(float(np.max(self.mi)), EPS)
        self.max_data = max(float(np.max(self.data_in + self.data_out)), 1.0)
        self.max_deg = max(float(np.max(self.in_deg + self.out_deg)), 1.0)
        self.total_mi = max(float(np.sum(self.mi)), EPS)

        self.norm_mi = self.mi / self.max_mi
        self.norm_din = self.data_in / self.max_data
        self.norm_dout = self.data_out / self.max_data
        self.norm_rank = self.upward_rank / self.max_rank
        self.norm_lvl = self.level / self.max_lvl
        self.norm_cdepth = self.crit_depth / self.R_M
        self.norm_indeg = self.in_deg / self.max_deg
        self.norm_outdeg = self.out_deg / self.max_deg
        self.norm_rem = self.remaining_work / self.total_mi

    def _topological_sort(self):
        indeg = {t.id: len(self.w.parents[t.id]) for t in self.w.tasks}
        q = deque([t.id for t in self.w.tasks if indeg[t.id] == 0])
        order = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in self.w.children[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        return order

    def _compute_levels(self):
        lvl = np.zeros(self.n_tasks, dtype=np.float64)
        for u in self.topo_order:
            ui = self.w.tindex[u]
            for v in self.w.children[u]:
                vi = self.w.tindex[v]
                if lvl[ui] + 1 > lvl[vi]:
                    lvl[vi] = lvl[ui] + 1
        return lvl

    def _compute_upward_rank(self):
        rank = np.zeros(self.n_tasks, dtype=np.float64)
        avg_exec = self.mi / self.mean_mips
        for u in reversed(self.topo_order):
            ui = self.w.tindex[u]
            max_succ = 0.0
            for v in self.w.children[u]:
                vi = self.w.tindex[v]
                comm = (8.0 * self.w.edge_kb[(u, v)]) / (1000.0 * self.mean_bw)
                val = comm + rank[vi]
                if val > max_succ:
                    max_succ = val
            rank[ui] = avg_exec[ui] + max_succ
        return rank

    def _compute_critical_depth(self):
        fastest_exec = self.mi / self.max_mips
        cdepth = np.zeros(self.n_tasks, dtype=np.float64)
        for u in reversed(self.topo_order):
            ui = self.w.tindex[u]
            max_c = 0.0
            for v in self.w.children[u]:
                vi = self.w.tindex[v]
                if cdepth[vi] > max_c:
                    max_c = cdepth[vi]
            cdepth[ui] = fastest_exec[ui] + max_c
        return cdepth

    def _compute_remaining_subgraph_work(self):
        desc_sets = [set() for _ in range(self.n_tasks)]
        for u in reversed(self.topo_order):
            ui = self.w.tindex[u]
            desc_sets[ui].add(ui)
            for v in self.w.children[u]:
                vi = self.w.tindex[v]
                desc_sets[ui].update(desc_sets[vi])
        return np.array([sum(self.mi[idx] for idx in s) for s in desc_sets], dtype=np.float64)

    def _compute_scales(self):
        total_mi = float(np.sum(self.mi))
        sum_mips = float(np.sum(self.mips))
        cp_fastest = float(np.max(self.crit_depth))
        R_M = max(total_mi / max(sum_mips, EPS), cp_fastest, 1.0)

        dur_mat = self.mi[:, None] / self.mips[None, :]
        R_E = max(float(np.sum(np.min(dur_mat * self.active_w[None, :], axis=1))), 1.0)
        R_C = max(float(np.sum(np.min(dur_mat * self.price[None, :], axis=1))), 1.0)
        R_L = max(1.0, float(np.mean(self.deadlines_arr)), float(np.max(self.deadlines_arr)) / math.sqrt(max(1, self.n_tasks)))
        return R_M, R_E, R_C, R_L

    def extract_state_and_pairs(self, env: EventDrivenEnv, obs: dict):
        candidates = obs['candidates']
        n_cand = len(candidates)
        t_now = obs['time_s']
        n_comp = obs['completed_count']
        n_sched = obs['scheduled_count']
        ready_tasks = obs['ready_tasks']
        free_vms = obs['free_vms']
        n_ready = len(ready_tasks)
        n_free = len(free_vms)

        avail_vals = np.array([env.available[v.id] for v in self.w.vms], dtype=np.float64)
        busy_vals = np.array([env.busy[v.id] for v in self.w.vms], dtype=np.float64)

        acc_active_e = float(np.sum(busy_vals * self.active_w))
        acc_idle_e = float(np.sum(np.maximum(0.0, t_now - busy_vals) * self.idle_w))
        acc_cost = float(np.sum(busy_vals * self.price))
        current_late = sum(max(0.0, env.finish[tid] - self.w.deadlines[tid]) for tid in env.completed)

        if ready_tasks:
            r_idx = [self.w.tindex[tid] for tid in ready_tasks]
            min_durs = self.mi[r_idx] / self.max_mips
            ready_slacks = (self.deadlines_arr[r_idx] - (t_now + min_durs)) / self.R_M
            min_ready_slack = float(np.min(ready_slacks))
            urgent_ratio = float(np.mean(ready_slacks <= 0.015))
        else:
            min_ready_slack = 0.0
            urgent_ratio = 0.0

        global_state = np.clip(np.array([
            t_now / self.R_M,
            n_comp / self.n_tasks,
            (self.n_tasks - n_sched) / self.n_tasks,
            n_ready / self.n_tasks,
            n_free / self.n_vms,
            float(np.mean(avail_vals)) / self.R_M,
            float(np.max(avail_vals)) / self.R_M,
            (acc_active_e + acc_idle_e) / self.R_E,
            acc_cost / self.R_C,
            current_late / self.R_L,
            min_ready_slack,
            urgent_ratio
        ], dtype=np.float32), -10.0, 10.0)

        ti_arr = np.array([self.w.tindex[c['task_id']] for c in candidates], dtype=np.int64)
        vi_arr = np.array([self.w.vindex[c['vm_id']] for c in candidates], dtype=np.int64)

        est_arr = np.array([c['est_s'] for c in candidates], dtype=np.float64)
        eft_arr = np.array([c['eft_s'] for c in candidates], dtype=np.float64)
        exec_arr = np.array([c['execution_s'] for c in candidates], dtype=np.float64)
        cost_arr = np.array([c['cost_cents'] for c in candidates], dtype=np.float64)
        tard_arr = np.array([c['immediate_tardiness_s'] for c in candidates], dtype=np.float64)

        # Exact marginal energy identity: (P_active - P_idle)*dur + makespan_ext * sum(P_idle)
        max_avail_now = float(np.max(avail_vals))
        makespan_ext = np.maximum(0.0, eft_arr - max_avail_now)
        marginal_eng_arr = exec_arr * self.dyn_w[vi_arr] + makespan_ext * self.sum_idle_w

        eft_mat = eft_arr.reshape(n_ready, n_free)
        eng_mat = marginal_eng_arr.reshape(n_ready, n_free)
        cost_mat = cost_arr.reshape(n_ready, n_free)

        min_eft_per_task = np.repeat(np.min(eft_mat, axis=1), n_free)
        min_eng_per_task = np.repeat(np.min(eng_mat, axis=1), n_free)
        min_cost_per_task = np.repeat(np.min(cost_mat, axis=1), n_free)

        due_arr = self.deadlines_arr[ti_arr]
        slack_arr = due_arr - eft_arr
        best_task_slack = due_arr - min_eft_per_task
        urgency_score = np.clip(1.0 - (best_task_slack / (0.025 * self.R_M)), -2.0, 5.0)
        slack_loss = np.maximum(0.0, eft_arr - min_eft_per_task) / self.R_M

        wait_arr = np.maximum(0.0, est_arr - t_now)
        comm_arr = np.maximum(0.0, wait_arr)

        pair_feats = np.zeros((n_cand, 40), dtype=np.float32)
        pair_feats[:, 0:10] = global_state[0:10]

        pair_feats[:, 10] = self.norm_mi[ti_arr]
        pair_feats[:, 11] = self.norm_din[ti_arr]
        pair_feats[:, 12] = self.norm_dout[ti_arr]
        pair_feats[:, 13] = self.norm_rank[ti_arr]
        pair_feats[:, 14] = self.norm_lvl[ti_arr]
        pair_feats[:, 15] = self.norm_cdepth[ti_arr]
        pair_feats[:, 16] = self.norm_indeg[ti_arr]
        pair_feats[:, 17] = self.norm_outdeg[ti_arr]
        pair_feats[:, 18] = self.norm_rem[ti_arr]
        pair_feats[:, 19] = urgency_score

        pair_feats[:, 20] = self.mips[vi_arr] / self.max_mips
        pair_feats[:, 21] = self.cost_per_mi[vi_arr] / max(float(np.max(self.cost_per_mi)), EPS)
        pair_feats[:, 22] = self.eng_per_mi[vi_arr] / max(float(np.max(self.eng_per_mi)), EPS)
        pair_feats[:, 23] = self.idle_w[vi_arr] / max(float(np.max(self.active_w)), EPS)
        pair_feats[:, 24] = self.vm_is_fog[vi_arr]
        pair_feats[:, 25] = avail_vals[vi_arr] / self.R_M
        pair_feats[:, 26] = busy_vals[vi_arr] / max(t_now, 1.0)

        pair_feats[:, 27] = est_arr / self.R_M
        pair_feats[:, 28] = eft_arr / self.R_M
        pair_feats[:, 29] = exec_arr / self.R_M
        pair_feats[:, 30] = comm_arr / self.R_M
        pair_feats[:, 31] = wait_arr / self.R_M
        pair_feats[:, 32] = marginal_eng_arr / self.R_E
        pair_feats[:, 33] = cost_arr / self.R_C
        pair_feats[:, 34] = tard_arr / self.R_L
        pair_feats[:, 35] = np.clip(slack_arr / self.R_M, -5.0, 5.0)
        pair_feats[:, 36] = slack_loss
        pair_feats[:, 37] = (marginal_eng_arr - min_eng_per_task) / self.R_E
        pair_feats[:, 38] = (cost_arr - min_cost_per_task) / self.R_C
        pair_feats[:, 39] = makespan_ext / self.R_M

        pair_feats = np.clip(pair_feats, -10.0, 10.0)
        return global_state, pair_feats, candidates
