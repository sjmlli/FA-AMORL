# Benchmark Protocol and Dataset Semantics (Authoritative for This Release)

## 1. Fixed environment

Each source JSON describes tasks, directed dependency edges, VM characteristics, and layer-pair communication bandwidth. All 33 JSON files are copied byte-for-byte from the supplied `all.zip`. Data labels and any original `deadline_ms` fields are NOT the comparison due dates. The authoritative due dates are the matching `deadlines/<instance_stem>.csv`, computed once using deterministic minimum-EFT reference scheduling at factor 1.10. They must never be changed based on a student's results.

Workflow compute time: `p_ij = mi_i / mips_j` (seconds). If parent and child use different VMs, `transfer_s = 8 * data_kb / (1000 * layer_pair_bw_mbps)`; otherwise 0. Source JSON `prop_delay_ms` is deliberately not added, as in the paper. VM cost rate is `price_cent_per_s` (cents/second); reported energy is joules and cost is cents.

The simulator is event-driven and reserves a free VM when the RL agent selects a ready-task/free-VM pair; its start time may be later than the decision time due to parent transfer. Once reserved, the VM cannot accept another task until that assignment completes. There are no arbitrary time slots, preemption, migration or dynamic VM arrivals in the primary benchmark.

## 2. Decision action set

At every decision state `s`, `ready_tasks` are unscheduled tasks with all parents completed and `free_vms` are the currently available VMs. The raw feasible set is the complete Cartesian product. `observe()['candidates']` enumerates every physically allowed pair and returns its immediate projection. All such pairs must be represented in final RL policy scoring. No learned or heuristic shortlist may remove feasible pairs BEFORE final learned-policy consideration. Action masking is allowed only for physically invalid actions.

**Final decision authority:** A learned RL actor/Q-network must select the actual `(task_id, vm_id)` pair, either by a deterministic greedy evaluation policy or by actor sampling at training time. Heuristics can be features, reward terms, auxiliary losses, imitation warm starts and hypothetical rollout policies; they may NOT overwrite the final learned selection.

## 3. Hypothetical future evaluation

`env.fork()` returns an independent copy of the current simulator. It does not predict or optimize anything: students must create a learned future-effect estimator, bounded lookahead or their own scientifically motivated mechanism. Never infer a counterfactual outcome by reading the recorded future from a different evaluation episode. Any hypothetical future steps and simulator calls must be counted in the computational budget. The DAG is fully known ex ante; the future ready set is determined by current actions, dependencies and system progression.

## 4. Four physical outcomes (all lower is better)

`M = max_i F_i`
`E = sum_j [Pactive_j * H_j + Pidle_j * (M-H_j)]`
`C = sum_i [c_vm(i) * p_i,vm(i)]`
`L = sum_i max(0, F_i - due_i)`

Here `H_j` is the sum of execution busy times of VM `j`, not wall-clock occupancy including future reservations; idle power is applied for the remainder of the makespan. Deadline tardiness is total task-level lateness in seconds (soft due dates); it is not a hard-deadline feasibility check. The test platform includes all VMs in the energy sum, including unused machines. No alternate evaluation formula is allowed for final scores.

## 5. Identical evaluator rule

Every one of the 45 submitted full schedules must be replayed through `benchmark.replay_schedule`, which independently verifies uniqueness, precedence, resource non-overlap and the exact deterministic execution model. Never accept a student's claimed metric without replay. The benchmark does not choose scheduling actions.

## 6. Fairness and claims

Primary comparison is per-instance optimization, not zero-shot generalization: published DAQ-TORL trains 20 episodes per instance and then uses epsilon=0 final inference. State additional rollout calls, gradient steps, training time, inference time, hardware, and all tuning budget. Equal episodes do NOT mean equal computational cost. Separate any additional training/transfer experiments.

Scientific workflows CyberShake, Inspiral, and Montage are each ONE fixed topology with five stochastic seeds (42, 1042, 2042, 3042, 4042), not fifteen independent topologies. Synthetic repeat k uses the seed 42 + 1000 × (k−1). Synthetic S1/S2/S3 each have ten independent DAGs. A paired statistical claim requires a baseline outcome matched at the individual-instance level and a common evaluator. The paper's group means and standard deviations alone are insufficient to reconstruct the paired differences.

There is a single strict excellence target: **greater than 5.0% improvement in EACH of M, E, C and L in EACH of the six groups**, versus a validated, same-evaluator reference and with required statistical evidence on the 30 independent synthetic DAGs. This is intentionally ambitious and not guaranteed attainable. Thresholds must never be lowered after looking at results.

Do not claim novelty or publication acceptance merely from the presence of GNN, Transformer, model-based rollouts or adaptive weights. A clear mechanism, related-work review, diagnostic experiments, replicability, statistical evidence, and honest limits are essential.
