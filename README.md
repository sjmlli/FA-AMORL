# Optional Research Challenge 02: Student Release

**Course:** Distributed Systems | **Language:** English | **Status:** Optional, advanced research

Start with `Research_Challenge_02_EN.pdf`. The research challenge requires a new event-driven, reinforcement-learning-controlled, future-aware and state-adaptive multi-objective DAG workflow scheduler. The learned RL policy must make the FINAL task-VM decision.

## Contents

| Path | Contents |
|---|---|
| `Research_Challenge_02_EN.pdf` | Formal assignment, deliverables, excellence thresholds |
| `Research_Challenge_02_EN.docx` | Editable English assignment |
| `paper/DAQ-TORL_paper.pdf` | Published paper provided by the instructor |
| `data/*.json` | Exactly 33 original workflow instances (30 synthetic, 3 Pegasus-derived) |
| `deadlines/*.csv` | 33 fixed calibrated per-task deadline vectors |
| `benchmark/core.py` | Public policy-free event-driven simulator, evaluator and clone API |
| `benchmark/replay.py` | Independent deterministic replay validator |
| `benchmark/batch_validate.py` | Validates 45 student-supplied schedules over all 33 instances |
| `tests/test_environment.py` | Tests for benchmark mechanics only |
| `DATASET_MANIFEST.csv` | Source dataset hashes and counts |
| `BENCHMARK_PROTOCOL.md` | Data semantics, exact formulas and critical fairness rules |
| `smoke_test.py` | Environment exercise; no agent or trained baseline |

**There are NO provided RL agents, trained weights, decision heuristics, final schedules or DAQ-TORL reference code in this student package.**

## Quick start

Python 3.10+ required. The supplied simulator itself needs **standard-library Python only**. RL training may use PyTorch, NumPy and other packages selected by the student.

```bash
python -m unittest discover -s tests -v
python smoke_test.py
```

API example (not a scheduler):

```python
from benchmark import Workflow, EventDrivenEnv
w = Workflow('data/s1_big_tasks500_vms5_ccr1p0_rep1.json',
             'deadlines/s1_big_tasks500_vms5_ccr1p0_rep1.csv')
env = EventDrivenEnv(w)
state = env.observe()
all_feasible_pairs = state['candidates']
# The student's learned RL policy must score or assign probability to every pair.
# Use env.fork() only to evaluate hypothetical futures without mutating env.
# The policy must choose the final pair; no heuristic may override its selection.
```

At the end of an actual completed RL-generated episode, use `env.write_schedule('submission/schedules/<instance_stem>__seed<seed>.csv')`. Verify all final schedules with:

```bash
python -m benchmark.batch_validate --schedules submission/schedules --output submission/validated_metrics.csv
```

Exactly 45 files are required: one for each of 30 synthetic DAGs and five seeded schedules for each of three Pegasus-derived topologies. Name each `<instance_stem>__seed<seed>.csv`. Synthetic repeat k uses `42 + 1000 × (k-1)`; Pegasus uses seeds `42,1042,2042,3042,4042`. The replay checks physical constraints and recomputes metrics independently.

## Scientific validity

The official published article reports **group-level aggregates**, not individual baseline outcomes per DAG and seed. The provided deadlines were independently matched to the author-supplied v1.1 reference deadline generator with maximum absolute difference below 6e-10 seconds. However, **full 45-run numeric reproduction of the paper's DAQ-TORL results has not been certified**. A claim of statistically significant paired superiority cannot be finalized without the instructor's per-instance, same-evaluator baseline results. Do not present the paper's aggregates as individual baselines.

Review `BENCHMARK_PROTOCOL.md` carefully. `deadline_ms` in input JSON is NOT the fixed benchmark task due date. The additional `priority` attribute is not an optimal-action label.
