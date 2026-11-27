import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark.core import Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from src.agent import FAAMORLAgent


def bootstrap_ci(diffs_pct: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(diffs_pct)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs_pct[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def holm_adjust(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_vals[idx]
        val = max(prev, min(1.0, val))
        adj[idx] = val
        prev = val
    return adj


def run_untrained_control(ab_plan, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results_untrained.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    rows = []
    root = Path(__file__).resolve().parents[1]
    sched_dir = out_dir / "schedules"
    sched_dir.mkdir(parents=True, exist_ok=True)

    for inst, group, seed, filename in ab_plan:
        deadline_file = root / "deadlines" / f"{inst.stem}.csv"
        w = Workflow(inst, deadline_file)
        # Zero-episode untrained policy control
        agent = FAAMORLAgent(w, seed=int(seed))
        sched_file = sched_dir / filename
        ev_info = agent.evaluate(schedule_csv_path=str(sched_file), record_audit=False)
        rep = replay_schedule(inst, deadline_file, sched_file)
        rows.append({
            "method": "untrained",
            "instance": inst.stem,
            "group": group,
            "seed": int(seed),
            "filename": filename,
            **rep,
            "train_time_s": 0.0,
            "infer_time_s": ev_info["infer_time_s"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df


def main():
    root = Path(__file__).resolve().parents[1]
    res_dir = root / "results"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_base = pd.read_csv(res_dir / "baseline_daq_torl" / "results_daq_torl.csv")
    df_full = pd.read_csv(root / "submission" / "results_full.csv")
    df_val = pd.read_csv(root / "submission" / "validated_metrics.csv")

    # Verify exact match between results_full and validated_metrics
    merged_val = pd.merge(df_full, df_val, on=["instance", "group", "seed"], suffixes=("", "_val"))
    for col in ["makespan_s", "energy_j", "cost_cents", "sla_tardiness_s"]:
        max_diff = np.max(np.abs(merged_val[col] - merged_val[f"{col}_val"]))
        assert max_diff < 1e-5, f"Mismatch in {col}: {max_diff}"

    # Merge baseline and full for paired comparisons
    paired = pd.merge(
        df_base, df_full,
        on=["instance", "group", "seed"],
        suffixes=("_base", "_full")
    )

    metrics = [
        ("makespan_s", "Makespan M (s)"),
        ("energy_j", "Total Energy E (J)"),
        ("cost_cents", "Monetary Cost C (cents)"),
        ("sla_tardiness_s", "SLA Tardiness L (s)"),
    ]

    # 1. Group-level summary across all 6 groups
    groups_order = ["S1", "S2", "S3", "CyberShake", "Inspiral", "Montage"]
    group_rows = []
    for g in groups_order:
        sub = paired[paired["group"] == g]
        row = {"Group": g, "N": len(sub)}
        for m_col, _ in metrics:
            b_mean = sub[f"{m_col}_base"].mean()
            b_sd = sub[f"{m_col}_base"].std(ddof=1)
            f_mean = sub[f"{m_col}_full"].mean()
            f_sd = sub[f"{m_col}_full"].std(ddof=1)
            imp_pct = 100.0 * (b_mean - f_mean) / max(abs(b_mean), 1e-9)
            row[f"{m_col}_base_mean"] = b_mean
            row[f"{m_col}_base_sd"] = b_sd
            row[f"{m_col}_full_mean"] = f_mean
            row[f"{m_col}_full_sd"] = f_sd
            row[f"{m_col}_imp_pct"] = imp_pct
        group_rows.append(row)
    df_groups = pd.DataFrame(group_rows)

    # 2. Confirmatory Paired Statistical Tests on 30 Independent Synthetic DAGs (S1, S2, S3)
    syn = paired[paired["group"].isin(["S1", "S2", "S3"])].copy()
    stat_rows = []
    raw_pvals = []
    for m_col, m_label in metrics:
        b_vals = syn[f"{m_col}_base"].values
        f_vals = syn[f"{m_col}_full"].values
        imp_vec = 100.0 * (b_vals - f_vals) / np.maximum(np.abs(b_vals), 1e-9)
        mean_imp = float(np.mean(imp_vec))
        med_imp = float(np.median(imp_vec))
        ci_lo, ci_hi = bootstrap_ci(imp_vec)
        stat_res = stats.wilcoxon(b_vals, f_vals, alternative="two-sided")
        pval = float(stat_res.pvalue)
        raw_pvals.append(pval)
        # Rank-biserial correlation effect size
        n_pairs = len(b_vals)
        r_rb = float(1.0 - (2.0 * stat_res.statistic) / (n_pairs * (n_pairs + 1) / 2.0))
        stat_rows.append({
            "Metric": m_label,
            "col": m_col,
            "Mean_Imp_%": mean_imp,
            "Median_Imp_%": med_imp,
            "CI95_Low_%": ci_lo,
            "CI95_High_%": ci_hi,
            "Wilcoxon_W": float(stat_res.statistic),
            "p_raw": pval,
            "Effect_Size_r": r_rb,
        })
    adj_pvals = holm_adjust(raw_pvals)
    for r, p_adj in zip(stat_rows, adj_pvals):
        r["p_holm"] = float(p_adj)
    df_stats = pd.DataFrame(stat_rows)

    # 3. Ablation Suite Analysis (30 Synthetic + 3 Pegasus seed 42)
    plan = evaluation_plan(root / "data")
    ab_plan = [p for p in plan if (p[1] in ("S1", "S2", "S3")) or (p[2] == 42)]
    df_untrained = run_untrained_control(ab_plan, res_dir / "ablation_untrained")

    ab_variants = {
        "Full (FA-AMORL)": df_full,
        "w/o Future Estimator": pd.read_csv(res_dir / "ablation_no_future" / "results_no_future.csv"),
        "w/o Adaptive Weights": pd.read_csv(res_dir / "ablation_fixed_weights" / "results_fixed_weights.csv"),
        "w/o Cross-Pair Context": pd.read_csv(res_dir / "ablation_no_cross_ctx" / "results_no_cross_ctx.csv"),
        "Untrained Control": df_untrained,
    }

    ab_keys = {(p[0].stem, int(p[2])) for p in ab_plan}
    ab_summary_rows = []
    full_ab = df_full[df_full.apply(lambda r: (r["instance"], int(r["seed"])) in ab_keys, axis=1)].sort_values(["instance", "seed"])

    for v_name, df_v in ab_variants.items():
        sub_v = df_v[df_v.apply(lambda r: (r["instance"], int(r["seed"])) in ab_keys, axis=1)].sort_values(["instance", "seed"])
        row = {"Variant": v_name}
        for m_col, _ in metrics:
            v_vals = sub_v[m_col].values
            f_vals = full_ab[m_col].values
            deg_pct = float(np.mean(100.0 * (v_vals - f_vals) / np.maximum(np.abs(f_vals), 1e-9)))
            row[f"{m_col}_mean"] = float(np.mean(v_vals))
            row[f"{m_col}_deg_vs_full_%"] = deg_pct
        ab_summary_rows.append(row)
    df_ablation = pd.DataFrame(ab_summary_rows)

    # 4. Compute Budget, Forecast Calibration & Adaptive Weight Trajectory Audit
    budget_rows = []
    for g in groups_order:
        sub_f = df_full[df_full["group"] == g]
        sub_b = df_base[df_base["group"] == g]
        budget_rows.append({
            "Group": g,
            "DAQ_Train_s": float(sub_b["train_time_s"].mean()),
            "Ours_Train_s": float(sub_f["train_time_s"].mean()),
            "DAQ_Infer_s": float(sub_b["infer_time_s"].mean()),
            "Ours_Infer_s": float(sub_f["infer_time_s"].mean()),
            "Decision_ms": float(sub_f["mean_decision_ms"].mean()),
            "Env_Steps": float(sub_f["env_steps"].mean()),
            "Fork_Calls": float(sub_f["fork_calls"].mean()),
            "Fork_Steps": float(sub_f["fork_steps"].mean()),
            "Grad_Steps": float(sub_f["grad_steps"].mean()),
            "Forecast_MAE": float(sub_f["forecast_mae"].mean()),
            "Forecast_RMSE": float(sub_f["forecast_rmse"].mean()),
        })
    df_budget = pd.DataFrame(budget_rows)

    # Save tables to Markdown & JSON
    md_lines = [
        "# Complete Experimental & Statistical Summary\n",
        "## Table 1: Group-Level Performance Comparison (Mean ± SD across 6 Groups)\n",
        df_groups.to_markdown(index=False),
        "\n## Table 2: Confirmatory Paired Statistical Inference on 30 Independent Synthetic DAGs\n",
        df_stats.to_markdown(index=False),
        "\n## Table 3: Mandatory Ablation Study (Matched 20-Episode Budget, 33 Instances)\n",
        df_ablation.to_markdown(index=False),
        "\n## Table 4: Compute Budget, Latency & Future Forecast Calibration\n",
        df_budget.to_markdown(index=False),
    ]
    (res_dir / "paper_tables.md").write_text("\n".join(md_lines), encoding="utf-8")

    with open(res_dir / "paper_tables.json", "w", encoding="utf-8") as f:
        json.dump({
            "groups": group_rows,
            "synthetic_paired_stats": stat_rows,
            "ablation": ab_summary_rows,
            "budget_and_calibration": budget_rows,
        }, f, indent=2)

    # 5. Generate High-Resolution Publication Figures
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Figure 1: Normalized Performance Ratio (FA-AMORL / DAQ-TORL, <1.0 means FA-AMORL is better)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(groups_order))
    width = 0.2
    colors = ["#2b5c8f", "#388e3c", "#f57c00", "#d32f2f"]
    labels = ["Makespan (M)", "Energy (E)", "Cost (C)", "SLA Tardiness (L)"]
    for idx, ((m_col, _), lbl, col) in enumerate(zip(metrics, labels, colors)):
        ratios = [
            df_groups.loc[df_groups["Group"] == g, f"{m_col}_full_mean"].values[0] /
            max(df_groups.loc[df_groups["Group"] == g, f"{m_col}_base_mean"].values[0], 1e-9)
            for g in groups_order
        ]
        bars = ax.bar(x + (idx - 1.5) * width, ratios, width, label=lbl, color=col, alpha=0.9)
        for b, r_val in zip(bars, ratios):
            ax.text(b.get_x() + b.get_width() / 2, r_val + 0.02, f"{r_val:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="DAQ-TORL Baseline (1.00)")
    ax.set_xticks(x)
    ax.set_xticklabels(groups_order)
    ax.set_ylabel("Normalized Outcome Ratio (FA-AMORL / DAQ-TORL)")
    ax.set_title("Multi-Objective Outcome Comparison Across All 6 Workflow Groups (Lower is Better)")
    ax.set_ylim(0, 1.25)
    ax.legend(ncol=3, loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_group_comparison.png", dpi=300)
    plt.close()

    # Figure 2: SLA Tardiness (Log Scale) across all 6 groups
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b_sla = [df_groups.loc[df_groups["Group"] == g, "sla_tardiness_s_base_mean"].values[0] for g in groups_order]
    f_sla = [df_groups.loc[df_groups["Group"] == g, "sla_tardiness_s_full_mean"].values[0] for g in groups_order]
    ax.bar(x - 0.18, b_sla, 0.35, label="DAQ-TORL (Baseline)", color="#78909c")
    ax.bar(x + 0.18, f_sla, 0.35, label="FA-AMORL (Proposed)", color="#1e88e5")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(groups_order)
    ax.set_ylabel("Mean Task-Level SLA Tardiness (s, log scale)")
    ax.set_title("Task-Level SLA Tardiness Reduction Across Synthetic and Pegasus Workflows")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_sla_tardiness_log.png", dpi=300)
    plt.close()

    # Figure 3: Ablation Study Degradation vs Full FA-AMORL
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ab_plot = df_ablation[df_ablation["Variant"] != "Full (FA-AMORL)"]
    x_ab = np.arange(len(ab_plot))
    for idx, ((m_col, _), lbl, col) in enumerate(zip(metrics, labels, colors)):
        vals = ab_plot[f"{m_col}_deg_vs_full_%"].values
        ax.bar(x_ab + (idx - 1.5) * width, vals, width, label=lbl, color=col, alpha=0.9)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_yscale("symlog", linthresh=5.0)
    ax.set_xticks(x_ab)
    ax.set_xticklabels(ab_plot["Variant"].values, rotation=12)
    ax.set_ylabel("Degradation vs. Full FA-AMORL (%, symlog)")
    ax.set_title("Ablation Analysis: Impact of Removing Future Reasoning, Adaptive Weights & Cross-Context")
    ax.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_ablation_degradation.png", dpi=300)
    plt.close()

    # Figure 4: Dynamic Adaptive Preference Weight Trajectory w(t) on Representative Workflows
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    sample_audits = [
        ("CyberShake_1000__seed42__audit.json", "CyberShake-1000 (Data-Intensive)"),
        ("s3_big_tasks1000_vms5_ccr10p0_rep1__seed42__audit.json", "S3-1000 (High-CCR Synthetic)"),
    ]
    w_labels = ["$w_M(t)$ (Makespan)", "$w_E(t)$ (Energy)", "$w_C(t)$ (Cost)", "$w_L(t)$ (SLA Tardiness)"]
    for ax_i, (fname, title) in zip(axes, sample_audits):
        apath = root / "submission" / "audit_logs" / fname
        if apath.exists():
            adata = json.loads(apath.read_text(encoding="utf-8"))
            w_arr = np.array(adata["weight_trajectory_sampled"])
            prog = np.linspace(0, 100, len(w_arr))
            for k in range(4):
                ax_i.plot(prog, w_arr[:, k], label=w_labels[k], linewidth=2.0, color=colors[k])
            ax_i.set_title(title)
            ax_i.set_xlabel("Workflow Execution Progress (%)")
    axes[0].set_ylabel("Adaptive Objective Weight $w_k(t)$")
    axes[1].legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_adaptive_weights_trajectory.png", dpi=300)
    plt.close()

    print("=== ANALYSIS & PLOTS COMPLETE ===")
    print("Saved tables to: results/paper_tables.md and results/paper_tables.json")
    print("Saved figures to: figures/fig1_group_comparison.png ... fig4_adaptive_weights_trajectory.png")
    print("\n--- Synthetic 30-DAG Paired Statistical Summary ---")
    print(df_stats[["Metric", "Mean_Imp_%", "Median_Imp_%", "CI95_Low_%", "CI95_High_%", "p_holm", "Effect_Size_r"]].to_string(index=False))


if __name__ == "__main__":
    main()
