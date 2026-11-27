import math
import time
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark.core import Workflow, EventDrivenEnv, EPS
from src.features import GraphFeatureExtractor
from src.model import FAAMORLNetwork


class ReplayBuffer:
    def __init__(self, capacity: int = 25000):
        self.buf = deque(maxlen=capacity)

    def push(self, item):
        self.buf.append(item)

    def sample(self, batch_size: int):
        return random.sample(self.buf, min(batch_size, len(self.buf)))

    def __len__(self):
        return len(self.buf)


class FAAMORLAgent:
    """Future-Aware Adaptive Multi-Objective RL Scheduler (FA-AMORL)."""
    def __init__(
        self,
        workflow: Workflow,
        seed: int = 42,
        lr: float = 6e-4,
        gamma: float = 0.95,
        hidden_dim: int = 96,
        fork_interval: int = 35,
        fork_horizon: int = 2,
        use_future: bool = True,
        use_adaptive_weights: bool = True,
        use_cross_context: bool = True,
        verbose: bool = False,
    ):
        self.w = workflow
        self.seed = seed
        self.gamma = gamma
        self.fork_interval = fork_interval
        self.fork_horizon = fork_horizon
        self.use_future = use_future
        self.use_adaptive_weights = use_adaptive_weights
        self.use_cross_context = use_cross_context
        self.verbose = verbose

        self._set_seed(seed)
        self.device = torch.device("cpu")
        self.fe = GraphFeatureExtractor(workflow)

        self.q_net = FAAMORLNetwork(
            pair_dim=40,
            global_dim=12,
            hidden_dim=hidden_dim,
            use_future=use_future,
            use_adaptive_weights=use_adaptive_weights,
            use_cross_context=use_cross_context,
        ).to(self.device)

        self.target_net = FAAMORLNetwork(
            pair_dim=40,
            global_dim=12,
            hidden_dim=hidden_dim,
            use_future=use_future,
            use_adaptive_weights=use_adaptive_weights,
            use_cross_context=use_cross_context,
        ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(capacity=25000)

        self.total_env_steps = 0
        self.total_fork_calls = 0
        self.total_fork_steps = 0
        self.total_grad_steps = 0

    def _set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def _compute_counterfactual_target(self, env: EventDrivenEnv, cand: dict, count_budget: bool = True) -> np.ndarray:
        if count_budget:
            self.total_fork_calls += 1
        sim = env.fork()
        tid = cand['task_id']
        vid = cand['vm_id']
        ti = self.w.tindex[tid]

        obs_next = sim.step(tid, vid)
        if count_budget:
            self.total_fork_steps += 1

        cp_impact = (cand['eft_s'] + self.fe.crit_depth[ti] - cand['execution_s']) / self.fe.R_M

        children = self.w.children[tid]
        if children:
            child_delays = []
            for ch in children:
                best_ch_arr = min(
                    cand['eft_s'] + self.w.transfer_s(tid, ch, vid, v.id)
                    for v in self.w.vms
                )
                child_delays.append((best_ch_arr - cand['eft_s']) / self.fe.R_M)
            child_rel = float(np.mean(child_delays))
        else:
            child_rel = 0.0

        rollout_tardiness = 0.0
        steps_done = 0
        while not sim.done and steps_done < self.fork_horizon:
            cands_f = obs_next['candidates']
            if not cands_f:
                break
            best_c = min(cands_f, key=lambda x: x['eft_s'])
            obs_next = sim.step(best_c['task_id'], best_c['vm_id'])
            if count_budget:
                self.total_fork_steps += 1
            rollout_tardiness += best_c['immediate_tardiness_s'] / self.fe.R_L
            steps_done += 1

        free_ratio = len(obs_next['free_vms']) / max(1, self.fe.n_vms)
        contention = 1.0 - free_ratio
        tail_risk = (cand['immediate_tardiness_s'] / self.fe.R_L) + 0.5 * rollout_tardiness

        target = np.array([cp_impact, child_rel, contention, tail_risk], dtype=np.float32)
        return np.clip(target, -10.0, 10.0)

    def _vector_step_reward(self, cand: dict, p_row: np.ndarray) -> np.ndarray:
        r_m = (
            -3.0 * float(p_row[28])
            - 3.5 * float(p_row[31])
            - 2.8 * float(p_row[36])
            - 1.8 * float(p_row[39])
            + 0.4 * float(p_row[13])
        )
        r_e = (
            -2.4 * float(p_row[37])
            - 2.2 * float(p_row[28])
            - 2.5 * float(p_row[31])
            - 0.9 * float(p_row[22])
        )
        r_c = (
            -2.6 * float(p_row[38])
            - 1.3 * float(p_row[21])
            - 1.2 * float(p_row[31])
        )

        late = cand['immediate_tardiness_s']
        tard_pen = 0.0 if late <= 1e-9 else min(6.0, 1.0 + 2.5 * (late / self.fe.R_L))
        r_l = (
            -tard_pen
            - 3.0 * float(p_row[36]) * (1.0 + max(0.0, float(p_row[19])))
            - 2.2 * float(p_row[31])
            + 0.5 * float(p_row[19])
        )

        return np.clip(np.array([r_m, r_e, r_c, r_l], dtype=np.float32), -8.0, 2.0)

    def _vector_terminal_reward(self, res: dict) -> np.ndarray:
        u = np.clip(np.array([
            res['makespan_s'] / self.fe.R_M,
            res['energy_j'] / self.fe.R_E,
            res['cost_cents'] / self.fe.R_C,
            res['sla_tardiness_s'] / self.fe.R_L,
        ], dtype=np.float32), 0.0, 8.0)
        return np.clip(-4.0 * u, -25.0, 0.0)

    def _auxiliary_critic_targets(self, p_s: np.ndarray) -> np.ndarray:
        if p_s.shape[0] <= 1:
            return np.zeros((p_s.shape[0], 4), dtype=np.float32)
        q_m = (
            -3.5 * p_s[:, 28]
            - 4.2 * p_s[:, 31]
            - 3.2 * p_s[:, 36]
            - 2.0 * p_s[:, 39]
            + 0.45 * p_s[:, 13]
            + 0.30 * p_s[:, 15]
        )
        q_e = (
            -2.8 * p_s[:, 37]
            - 2.6 * p_s[:, 28]
            - 3.0 * p_s[:, 31]
            - 1.0 * p_s[:, 22]
        )
        q_c = (
            -3.2 * p_s[:, 38]
            - 1.5 * p_s[:, 21]
            - 1.5 * p_s[:, 31]
        )
        q_l = (
            -4.5 * p_s[:, 34]
            - 3.5 * p_s[:, 36] * (1.0 + np.maximum(0.0, p_s[:, 19]))
            - 2.5 * p_s[:, 31]
            + 0.65 * p_s[:, 19]
        )
        mat = np.stack([q_m, q_e, q_c, q_l], axis=1)
        mean = np.mean(mat, axis=0, keepdims=True)
        std = np.std(mat, axis=0, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        return ((mat - mean) / std).astype(np.float32)

    def _update_networks(self, batch_size: int = 12):
        if len(self.replay) < batch_size:
            return

        batch = self.replay.sample(batch_size)
        self.optimizer.zero_grad()

        q_vec_preds = []
        y_vec_targets = []
        aux_losses = []
        f_losses = []
        pref_losses = []

        for (g_s, p_s, act_idx, r_vec, g_next, p_next, done, cf_target) in batch:
            g_t = torch.from_numpy(g_s)
            p_t = torch.from_numpy(p_s)

            _, q_vec, f_pred, w_pred = self.q_net(g_t, p_t)
            q_vec_preds.append(q_vec[act_idx])

            if q_vec.shape[0] > 1:
                aux_tgt = torch.from_numpy(self._auxiliary_critic_targets(p_s))
                std_q = q_vec.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-4)
                q_norm = (q_vec - q_vec.mean(dim=0, keepdim=True)) / std_q
                aux_losses.append(F.smooth_l1_loss(q_norm, aux_tgt))

            with torch.no_grad():
                r_t = torch.from_numpy(r_vec)
                if done or p_next is None or len(p_next) == 0:
                    y_vec = r_t
                else:
                    gn_t = torch.from_numpy(g_next)
                    pn_t = torch.from_numpy(p_next)
                    q_sc_on, _, _, _ = self.q_net(gn_t, pn_t)
                    best_next = int(torch.argmax(q_sc_on).item())
                    _, q_vec_tg, _, _ = self.target_net(gn_t, pn_t)
                    y_vec = r_t + self.gamma * q_vec_tg[best_next]
            y_vec_targets.append(y_vec)

            if self.use_future and cf_target is not None:
                f_losses.append(F.smooth_l1_loss(f_pred[act_idx], torch.from_numpy(cf_target)))

            if self.use_adaptive_weights:
                with torch.no_grad():
                    stress = torch.tensor([
                        1.25 + 0.70 * max(0.0, float(g_s[0])),
                        1.15 + 0.55 * max(0.0, float(g_s[7])),
                        1.15 + 0.55 * max(0.0, float(g_s[8])),
                        1.15 + 1.25 * max(0.0, float(g_s[9])) + 1.00 * max(0.0, float(g_s[11])),
                    ], dtype=torch.float32)
                    target_w = stress / stress.sum()
                ent = -torch.sum(w_pred * torch.log(w_pred + 1e-8))
                pref_losses.append(F.mse_loss(w_pred, target_w) - 0.01 * ent)

        q_loss = F.smooth_l1_loss(torch.stack(q_vec_preds), torch.stack(y_vec_targets))
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else 0.0
        f_loss = torch.stack(f_losses).mean() if f_losses else 0.0
        p_loss = torch.stack(pref_losses).mean() if pref_losses else 0.0

        loss = q_loss + 0.75 * aux_loss + 0.5 * f_loss + 0.5 * p_loss
        if torch.isnan(loss):
            return
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
        self.optimizer.step()
        self.total_grad_steps += 1

        if self.total_grad_steps % 60 == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def train(self, episodes: int = 20):
        t0 = time.perf_counter()
        eps = 0.20
        history = []

        for ep in range(episodes):
            env = EventDrivenEnv(self.w)
            obs = env.observe()
            ep_reward = 0.0
            step_idx = 0

            while not env.done:
                g_s, p_s, candidates = self.fe.extract_state_and_pairs(env, obs)
                n_cand = len(candidates)

                with torch.no_grad():
                    q_scalar, _, _, weights_t = self.q_net(torch.from_numpy(g_s), torch.from_numpy(p_s))
                    weights_np = weights_t.numpy()

                if random.random() < eps:
                    act_idx = random.randrange(n_cand)
                else:
                    act_idx = int(torch.argmax(q_scalar).item())

                chosen = candidates[act_idx]

                cf_target = None
                if self.use_future and (step_idx % self.fork_interval == 0):
                    cf_target = self._compute_counterfactual_target(env, chosen, count_budget=True)

                obs_next = env.step(chosen['task_id'], chosen['vm_id'])
                self.total_env_steps += 1
                step_idx += 1

                r_vec = self._vector_step_reward(chosen, p_s[act_idx])
                if env.done:
                    res = env.result()
                    r_vec = np.clip(r_vec + self._vector_terminal_reward(res), -30.0, 2.0)
                    g_next, p_next = None, None
                else:
                    g_next, p_next, _ = self.fe.extract_state_and_pairs(env, obs_next)

                self.replay.push((g_s, p_s, act_idx, r_vec, g_next, p_next, env.done, cf_target))
                ep_reward += float(np.dot(weights_np, r_vec))
                obs = obs_next

                if step_idx % 8 == 0:
                    self._update_networks(batch_size=12)

            eps = max(0.01, eps * 0.88)
            history.append({'episode': ep + 1, 'reward': ep_reward})
            if self.verbose:
                print(f"    [FA-AMORL] Ep {ep+1:02d}/{episodes} | Reward={ep_reward:.2f} | Elapsed={time.perf_counter()-t0:.1f}s", flush=True)

        return {
            'train_time_s': time.perf_counter() - t0,
            'env_steps': self.total_env_steps,
            'fork_calls': self.total_fork_calls,
            'fork_steps': self.total_fork_steps,
            'grad_steps': self.total_grad_steps,
            'history': history,
        }

    def evaluate(self, schedule_csv_path: str = None, record_audit: bool = True):
        t0 = time.perf_counter()
        self.q_net.eval()
        env = EventDrivenEnv(self.w)
        obs = env.observe()

        audit_log = []
        decision_latencies_ms = []
        forecast_abs_errors = []
        forecast_sq_errors = []
        counterfactual_samples = []

        step_num = 0
        while not env.done:
            td0 = time.perf_counter()
            g_s, p_s, candidates = self.fe.extract_state_and_pairs(env, obs)
            n_cand = len(candidates)

            with torch.no_grad():
                q_scalar, _, f_pred, weights_t = self.q_net(torch.from_numpy(g_s), torch.from_numpy(p_s))
                q_np = q_scalar.numpy()
                f_np = f_pred.numpy()
                w_np = weights_t.numpy()

            act_idx = int(np.argmax(q_np))
            chosen = candidates[act_idx]
            lat_ms = (time.perf_counter() - td0) * 1000.0
            decision_latencies_ms.append(lat_ms)

            if record_audit:
                # Audit forecast calibration every 50 steps using an independent env.fork() check
                if self.use_future and (step_num % 50 == 0):
                    gt_future = self._compute_counterfactual_target(env, chosen, count_budget=False)
                    err = np.abs(f_np[act_idx] - gt_future)
                    forecast_abs_errors.append(err)
                    forecast_sq_errors.append(err ** 2)

                    if n_cand >= 2 and len(counterfactual_samples) < 5:
                        alt_idx = int(np.argmin(q_np))
                        alt_cand = candidates[alt_idx]
                        alt_gt = self._compute_counterfactual_target(env, alt_cand, count_budget=False)
                        counterfactual_samples.append({
                            'decision_order': step_num + 1,
                            'time_s': float(obs['time_s']),
                            'feasible_pairs': n_cand,
                            'selected_pair': [chosen['task_id'], chosen['vm_id']],
                            'selected_q': float(q_np[act_idx]),
                            'selected_pred_future': [float(x) for x in f_np[act_idx]],
                            'selected_target_future': [float(x) for x in gt_future],
                            'runner_down_pair': [alt_cand['task_id'], alt_cand['vm_id']],
                            'runner_down_q': float(q_np[alt_idx]),
                            'runner_down_pred_future': [float(x) for x in f_np[alt_idx]],
                            'runner_down_target_future': [float(x) for x in alt_gt],
                        })

                audit_log.append({
                    'decision_order': step_num + 1,
                    'time_s': float(obs['time_s']),
                    'feasible_pairs': n_cand,
                    'evaluated_pairs': n_cand,
                    'action_mask_applied': False,
                    'selected_task': chosen['task_id'],
                    'selected_vm': chosen['vm_id'],
                    'selected_q': float(q_np[act_idx]),
                    'mean_q': float(np.mean(q_np)),
                    'weights': [float(x) for x in w_np],
                    'selected_future_pred': [float(x) for x in f_np[act_idx]],
                })

            obs = env.step(chosen['task_id'], chosen['vm_id'])
            step_num += 1

        infer_time_s = time.perf_counter() - t0
        metrics = env.result()
        if schedule_csv_path is not None:
            env.write_schedule(schedule_csv_path)

        forecast_mae = float(np.mean(forecast_abs_errors)) if forecast_abs_errors else 0.0
        forecast_rmse = float(np.sqrt(np.mean(forecast_sq_errors))) if forecast_sq_errors else 0.0

        return {
            'metrics': metrics,
            'infer_time_s': infer_time_s,
            'mean_decision_ms': float(np.mean(decision_latencies_ms)),
            'forecast_mae': forecast_mae,
            'forecast_rmse': forecast_rmse,
            'counterfactual_samples': counterfactual_samples,
            'audit_log': audit_log,
        }


class DAQTORLBaselineAgent:
    """Vectorized fast implementation of DAQ-TORL reference baseline."""
    def __init__(self, workflow: Workflow, seed: int = 42, verbose: bool = False):
        self.w = workflow
        self.seed = seed
        self.verbose = verbose
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.fe = GraphFeatureExtractor(workflow)
        self.net = nn.Sequential(
            nn.Linear(36, 96),
            nn.Tanh(),
            nn.Linear(96, 96),
            nn.Tanh(),
            nn.Linear(96, 1)
        )
        self.target_net = nn.Sequential(
            nn.Linear(36, 96),
            nn.Tanh(),
            nn.Linear(96, 96),
            nn.Tanh(),
            nn.Linear(96, 1)
        )
        self.target_net.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=3e-4)
        self.replay = deque(maxlen=50000)
        self.grad_steps = 0

    def _urgency_mask_and_cap(self, obs: dict, candidates: list, p_s: np.ndarray):
        R_M = self.fe.R_M
        delta = 0.01 * R_M
        tol = 0.002 * R_M

        by_task = {}
        for idx, c in enumerate(candidates):
            by_task.setdefault(c['task_id'], []).append((idx, c))

        best_slack = {}
        min_eft_task = {}
        for tid, items in by_task.items():
            min_eft = min(c['eft_s'] for _, c in items)
            min_eft_task[tid] = min_eft
            best_slack[tid] = self.w.deadlines[tid] - min_eft

        urgent_tasks = [tid for tid, sl in best_slack.items() if sl <= delta]
        max_urg = math.ceil(0.35 * len(by_task))
        if len(urgent_tasks) > max_urg:
            urgent_tasks = sorted(urgent_tasks, key=lambda t: best_slack[t])[:max_urg]
        urgent_set = set(urgent_tasks)

        protected_vms = set()
        for tid in urgent_set:
            near_best = [c['vm_id'] for _, c in by_task[tid] if c['eft_s'] <= min_eft_task[tid] + tol]
            if len(near_best) <= 2:
                protected_vms.update(near_best)

        masked = []
        for idx, c in enumerate(candidates):
            tid = c['task_id']
            vid = c['vm_id']
            if tid in urgent_set:
                masked.append((idx, c))
            else:
                if vid in protected_vms:
                    has_alt = any(
                        (oc['vm_id'] not in protected_vms) and (oc['eft_s'] <= min_eft_task[tid] + tol)
                        for _, oc in by_task[tid]
                    )
                    if not has_alt:
                        masked.append((idx, c))
                else:
                    masked.append((idx, c))

        if not masked:
            masked = list(enumerate(candidates))

        grouped = {}
        for idx, c in masked:
            grouped.setdefault(c['task_id'], []).append((idx, c))
        for tid in grouped:
            grouped[tid].sort(key=lambda x: x[1]['vm_id'])

        capped = []
        tids_sorted = sorted(grouped.keys())
        ptr = 0
        while len(capped) < 48:
            added = False
            for tid in tids_sorted:
                if ptr < len(grouped[tid]):
                    capped.append(grouped[tid][ptr])
                    added = True
                    if len(capped) >= 48:
                        break
            if not added:
                break
            ptr += 1

        sel_indices = [x[0] for x in capped]
        return [candidates[i] for i in sel_indices], p_s[sel_indices, :36]

    def _vectorized_update(self, batch_size: int = 64):
        if len(self.replay) < batch_size:
            return
        batch = random.sample(self.replay, batch_size)
        x_batch = torch.from_numpy(np.stack([b[0] for b in batch]))
        r_batch = torch.tensor([b[1] for b in batch], dtype=torch.float32)

        q_pred = self.net(x_batch).squeeze(-1)

        with torch.no_grad():
            next_vals = torch.zeros(batch_size, dtype=torch.float32)
            non_term_indices = [i for i, b in enumerate(batch) if (not b[3]) and (b[2] is not None)]
            if non_term_indices:
                sizes = [len(batch[i][2]) for i in non_term_indices]
                all_next = torch.from_numpy(np.concatenate([batch[i][2] for i in non_term_indices], axis=0))
                q_on = self.net(all_next).squeeze(-1)
                q_tg = self.target_net(all_next).squeeze(-1)

                offset = 0
                for idx_pos, sz in zip(non_term_indices, sizes):
                    a_star = int(torch.argmax(q_on[offset:offset + sz]).item())
                    next_vals[idx_pos] = q_tg[offset + a_star]
                    offset += sz

            y = r_batch + 0.95 * next_vals

        loss = F.mse_loss(q_pred, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
        self.opt.step()
        self.grad_steps += 1
        if self.grad_steps % 150 == 0:
            self.target_net.load_state_dict(self.net.state_dict())

    def train(self, episodes: int = 20):
        t0 = time.perf_counter()
        eps = 0.25
        for ep in range(episodes):
            env = EventDrivenEnv(self.w)
            obs = env.observe()
            step_idx = 0
            while not env.done:
                _, p_raw, c_raw = self.fe.extract_state_and_pairs(env, obs)
                cands, p_cap = self._urgency_mask_and_cap(obs, c_raw, p_raw)
                with torch.no_grad():
                    q_vals = self.net(torch.from_numpy(p_cap)).squeeze(-1)
                if random.random() < eps:
                    a_idx = random.randrange(len(cands))
                else:
                    a_idx = int(torch.argmax(q_vals).item())
                chosen = cands[a_idx]
                obs_next = env.step(chosen['task_id'], chosen['vm_id'])
                step_idx += 1

                z = np.array([
                    chosen['eft_s'] / self.fe.R_M,
                    chosen['active_energy_j'] / self.fe.R_E,
                    chosen['cost_cents'] / self.fe.R_C,
                    chosen['immediate_tardiness_s'] / self.fe.R_L,
                ], dtype=np.float32)
                l_a = chosen['immediate_tardiness_s']
                psi = 0.0 if l_a <= 1e-9 else min(6.0, 1.0 + l_a / self.fe.R_L)
                r = float(np.clip(-0.04 * 0.25 * float(np.sum(z)) - psi, -8.0, 1.0))

                if env.done:
                    res = env.result()
                    u = np.clip(np.array([
                        res['makespan_s'] / self.fe.R_M,
                        res['energy_j'] / self.fe.R_E,
                        res['cost_cents'] / self.fe.R_C,
                        res['sla_tardiness_s'] / self.fe.R_L,
                    ], dtype=np.float32), 0.0, 8.0)
                    u_tilde = np.array([u[0], u[1], u[2], 3.0 * u[3]], dtype=np.float32)
                    r_term = float(np.clip(-6.0 * 0.25 * float(np.sum(u_tilde)), -30.0, 2.0))
                    r = float(np.clip(r + r_term, -30.0, 2.0))
                    p_next_cap = None
                else:
                    _, p_n_raw, c_n_raw = self.fe.extract_state_and_pairs(env, obs_next)
                    _, p_next_cap = self._urgency_mask_and_cap(obs_next, c_n_raw, p_n_raw)

                self.replay.append((p_cap[a_idx], r, p_next_cap, env.done))
                obs = obs_next

                if step_idx % 2 == 0:
                    self._vectorized_update(batch_size=64)

            eps = max(0.03, eps * 0.965)
            if self.verbose:
                print(f"    [DAQ-TORL] Ep {ep+1:02d}/{episodes} | Elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        return {'train_time_s': time.perf_counter() - t0, 'grad_steps': self.grad_steps}

    def evaluate(self, schedule_csv_path: str = None):
        t0 = time.perf_counter()
        self.net.eval()
        env = EventDrivenEnv(self.w)
        obs = env.observe()
        while not env.done:
            _, p_raw, c_raw = self.fe.extract_state_and_pairs(env, obs)
            cands, p_cap = self._urgency_mask_and_cap(obs, c_raw, p_raw)
            with torch.no_grad():
                q_vals = self.net(torch.from_numpy(p_cap)).squeeze(-1)
            a_idx = int(torch.argmax(q_vals).item())
            chosen = cands[a_idx]
            obs = env.step(chosen['task_id'], chosen['vm_id'])
        if schedule_csv_path is not None:
            env.write_schedule(schedule_csv_path)
        return {'metrics': env.result(), 'infer_time_s': time.perf_counter() - t0}
