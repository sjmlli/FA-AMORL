import os
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch
torch.set_num_threads(1)

from benchmark.core import Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from src.agent import FAAMORLAgent, DAQTORLBaselineAgent


def run_single_task(args_tuple):
    (
        inst_path_str,
        deadline_path_str,
        group,
        seed,
        filename,
        out_dir_str,
        episodes,
        method,
    ) = args_tuple

    inst_path = Path(inst_path_str)
    deadline_path = Path(deadline_path_str)
    out_dir = Path(out_dir_str)
    sched_dir = out_dir / "schedules"
    sched_dir.mkdir(parents=True, exist_ok=True)
    sched_file = sched_dir / filename

    w = Workflow(inst_path, deadline_path)

    if method == "daq_torl":
        agent = DAQTORLBaselineAgent(w, seed=seed, verbose=(out_dir.name.startswith("quick")))
        tr_info = agent.train(episodes=episodes)
        ev_info = agent.evaluate(schedule_csv_path=str(sched_file))
        rep_metrics = replay_schedule(inst_path, deadline_path, sched_file)
        return {
            "method": method,
            "instance": inst_path.stem,
            "group": group,
            "seed": seed,
            "filename": filename,
            **rep_metrics,
            "train_time_s": tr_info["train_time_s"],
            "infer_time_s": ev_info["infer_time_s"],
            "grad_steps": tr_info["grad_steps"],
            "env_steps": episodes * len(w.tasks),
            "fork_calls": 0,
            "fork_steps": 0,
            "mean_decision_ms": (ev_info["infer_time_s"] * 1000.0) / len(w.tasks),
            "forecast_mae": 0.0,
            "forecast_rmse": 0.0,
        }

    cfg = {
        "full": dict(use_future=True, use_adaptive_weights=True, use_cross_context=True),
        "no_future": dict(use_future=False, use_adaptive_weights=True, use_cross_context=True),
        "fixed_weights": dict(use_future=True, use_adaptive_weights=False, use_cross_context=True),
        "no_cross_ctx": dict(use_future=True, use_adaptive_weights=True, use_cross_context=False),
    }[method]

    agent = FAAMORLAgent(w, seed=seed, verbose=(out_dir.name.startswith("quick")), **cfg)
    tr_info = agent.train(episodes=episodes)
    ev_info = agent.evaluate(schedule_csv_path=str(sched_file), record_audit=(method == "full"))
    rep_metrics = replay_schedule(inst_path, deadline_path, sched_file)

    if method == "full":
        audit_dir = out_dir / "audit_logs"
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_file = audit_dir / f"{inst_path.stem}__seed{seed}__audit.json"
        w_traj = [d["weights"] for d in ev_info["audit_log"][::10]]
        with open(audit_file, "w", encoding="utf-8") as f:
            json.dump({
                "instance": inst_path.stem,
                "group": group,
                "seed": seed,
                "budget": {
                    "episodes": episodes,
                    "env_steps": tr_info["env_steps"],
                    "fork_calls": tr_info["fork_calls"],
                    "fork_steps": tr_info["fork_steps"],
                    "grad_steps": tr_info["grad_steps"],
                    "train_time_s": tr_info["train_time_s"],
                    "infer_time_s": ev_info["infer_time_s"],
                    "forecast_mae": ev_info["forecast_mae"],
                    "forecast_rmse": ev_info["forecast_rmse"],
                },
                "counterfactual_samples": ev_info["counterfactual_samples"],
                "sample_decisions": ev_info["audit_log"][:40],
                "weight_trajectory_sampled": w_traj,
                "weight_trajectory_summary": {
                    "initial_weights": ev_info["audit_log"][0]["weights"] if ev_info["audit_log"] else [],
                    "mid_weights": ev_info["audit_log"][len(ev_info["audit_log"]) // 2]["weights"] if ev_info["audit_log"] else [],
                    "final_weights": ev_info["audit_log"][-1]["weights"] if ev_info["audit_log"] else [],
                }
            }, f, indent=2)

    return {
        "method": method,
        "instance": inst_path.stem,
        "group": group,
        "seed": seed,
        "filename": filename,
        **rep_metrics,
        "train_time_s": tr_info["train_time_s"],
        "infer_time_s": ev_info["infer_time_s"],
        "grad_steps": tr_info["grad_steps"],
        "env_steps": tr_info["env_steps"],
        "fork_calls": tr_info["fork_calls"],
        "fork_steps": tr_info["fork_steps"],
        "mean_decision_ms": ev_info["mean_decision_ms"],
        "forecast_mae": ev_info["forecast_mae"],
        "forecast_rmse": ev_info["forecast_rmse"],
    }


def run_batch(plan, out_dir: Path, episodes: int, method: str, workers: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"results_{method}.csv"

    existing_rows = []
    done_keys = set()
    if csv_path.exists():
        df_old = pd.read_csv(csv_path)
        existing_rows = df_old.to_dict("records")
        for r in existing_rows:
            sched_check = out_dir / "schedules" / r["filename"]
            if sched_check.exists():
                done_keys.add((r["instance"], int(r["seed"])))

    tasks = []
    root = Path(__file__).resolve().parents[1]
    for inst, group, seed, filename in plan:
        if (inst.stem, int(seed)) in done_keys:
            continue
        deadline_file = root / "deadlines" / f"{inst.stem}.csv"
        tasks.append((
            str(inst),
            str(deadline_file),
            group,
            int(seed),
            filename,
            str(out_dir),
            episodes,
            method,
        ))

    print(f"[{method.upper()}] Total runs: {len(plan)} | Already done: {len(done_keys)} | Remaining: {len(tasks)}")
    if not tasks:
        return pd.DataFrame(existing_rows)

    rows = list(existing_rows)
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_single_task, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            rows.append(res)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            elapsed = time.perf_counter() - t_start
            print(
                f"  [{method}] ({i}/{len(tasks)}) {res['filename']} -> "
                f"M={res['makespan_s']:.1f}s | E={res['energy_j']:.1e}J | "
                f"C={res['cost_cents']:.1f}c | L={res['sla_tardiness_s']:.1f}s "
                f"(Elapsed: {elapsed:.1f}s)",
                flush=True
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "full", "ablation"], default="quick")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    plan = evaluation_plan(root / "data")

    if args.mode == "quick":
        sub_plan = [plan[0]]
        print("=== QUICK SANITY CHECK ON 1 INSTANCE (20 EPISODES) ===")
        df_base = run_batch(sub_plan, root / "results" / "quick_baseline", args.episodes, "daq_torl", workers=1)
        df_ours = run_batch(sub_plan, root / "results" / "quick_ours", args.episodes, "full", workers=1)
        print("\n--- Quick Comparison ---")
        for k in ["makespan_s", "energy_j", "cost_cents", "sla_tardiness_s", "train_time_s", "infer_time_s"]:
            b_val = df_base[k].iloc[0]
            o_val = df_ours[k].iloc[0]
            imp = 100.0 * (b_val - o_val) / max(abs(b_val), 1e-9)
            print(f"{k:18s} | DAQ-TORL: {b_val:12.3f} | FA-AMORL: {o_val:12.3f} | Imp: {imp:+6.2f}%")

    elif args.mode == "full":
        print(f"=== FULL 45-RUN EVALUATION (Workers={args.workers}, Episodes={args.episodes}) ===")
        run_batch(plan, root / "results" / "baseline_daq_torl", args.episodes, "daq_torl", workers=args.workers)
        run_batch(plan, root / "submission", args.episodes, "full", workers=args.workers)

    elif args.mode == "ablation":
        ab_plan = [p for p in plan if (p[1] in ("S1", "S2", "S3")) or (p[2] == 42)]
        print(f"=== MANDATORY ABLATION SUITE ({len(ab_plan)} runs per variant) ===")
        for variant in ["no_future", "fixed_weights", "no_cross_ctx"]:
            run_batch(ab_plan, root / "results" / f"ablation_{variant}", args.episodes, variant, workers=args.workers)


if __name__ == "__main__":
    main()
