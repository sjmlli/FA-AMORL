# FA-AMORL: Future-Aware Adaptive Multi-Objective Reinforcement Learning for Complete-Action DAG Workflow Scheduling in Fog-Cloud Systems

**Author:** Soheil Jafari (Department of Computer Science, University of Guilan)  
**Paper:** [`paper/FA_AMORL_manuscript.pdf`](paper/FA_AMORL_manuscript.pdf)

---

## Overview

**FA-AMORL** is an event-driven, multi-objective Deep Reinforcement Learning (DRL) scheduler for Directed Acyclic Graph (DAG) workflows over heterogeneous fog-cloud environments. Unlike prior graph-aware RL schedulers (such as DAQ-TORL) that rely on deterministic pre-RL candidate pruning and static objective weights, FA-AMORL preserves **complete Cartesian action coverage** $\mathcal{A}(t) = \mathcal{R}(t) \times \mathcal{V}_{\text{free}}(t)$ and delegates final scheduling authority strictly to a learned multi-head Dueling Double-DQN policy.

### Key Architectural Contributions
1. **Complete Cartesian Pair-Level Evaluation:** Encodes every physically feasible `(task, VM)` pair into a 40-dimensional feature vector enriched with relative cross-pair context $(x_{ij,t} - \bar{x}_t)$ without pre-RL filtering or capping.
2. **Action-Conditioned Future Forecaster ($F_\phi$):** Predicts four downstream structural and SLA consequences (critical-path impact, successor release delay, post-rollout VM contention, and tail SLA risk), calibrated during training via bounded lookahead rollouts (`env.fork()`).
3. **State-Adaptive Multi-Objective Preferences ($G_\psi$):** Dynamically adjusts objective priority weights $w(t) = [w_M(t), w_E(t), w_C(t), w_L(t)]^\top$ in response to live system stress and deadline pressure.
4. **Pure RL Decision Authority:** At inference ($\epsilon = 0$), actions are selected purely via $\arg\max_{a \in \mathcal{A}(t)} Q_\theta(s, a; w(t))$ with zero post-RL heuristic overrides.

---

## Experimental Highlights

Evaluated across **30 independent synthetic DAGs** (S1–S3: 500 to 1,000 tasks) and **three 1,000-task Pegasus scientific workflows** (`CyberShake`, `Inspiral`, `Montage`) totaling 45 externally validated schedules:
* **SLA Tardiness Reduction:** Reduces mean task-level soft deadline tardiness by **90.8%–99.6%** across all six workflow groups compared to DAQ-TORL.
* **Statistical Significance:** Achieves statistically significant paired improvements on the 30 synthetic DAGs in SLA tardiness ($+94.46\%$, $p_{\text{Holm}} = 7.45 \times 10^{-9}$), makespan ($+1.84\%$, $p_{\text{Holm}} = 7.05 \times 10^{-6}$), and total energy ($+1.37\%$, $p_{\text{Holm}} = 7.05 \times 10^{-6}$).

<p align="center">
  <img src="figures/fig1_group_comparison.png" width="48%" alt="Group Comparison" />
  <img src="figures/fig2_sla_tardiness_log.png" width="48%" alt="SLA Tardiness Comparison" />
</p>

---

## Repository Structure

```text
FA-AMORL/
├── src/                      # FA-AMORL implementation (agent, forecaster, preference net, features)
│   ├── agent.py              # Multi-head Dueling Double-DQN & training loop
│   ├── model.py              # Neural architectures (Q-heads, Forecaster F_phi, Preference G_psi)
│   ├── features.py           # 40D Cartesian state-pair & cross-pair context encoder
│   ├── run_experiments.py    # Full benchmark & ablation runner
│   ├── infer.py              # Deterministic (epsilon=0) policy inference
│   └── analyze_and_plot.py   # Statistical tests (Wilcoxon/Holm/Bootstrap) & figure generation
├── benchmark/                # Event-driven fog-cloud simulator, replay & batch validators
├── data/                     # 33 workflow DAG instances (30 synthetic + 3 Pegasus topologies)
├── deadlines/                # Calibrated ex-ante soft task deadline vectors
├── submission/               # Validated schedules (45 CSVs), audit logs, and metrics
├── results/                  # Aggregated LaTeX/Markdown/JSON tables reported in the paper
├── figures/                  # Publication-ready figures
├── paper/                    # Manuscript LaTeX source and compiled PDF
├── requirements.txt          # Python dependencies
└── REPRODUCIBILITY.md        # Detailed step-by-step reproduction instructions
