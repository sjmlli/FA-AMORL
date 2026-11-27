# Reproducibility & Submission Guide: FA-AMORL

## 1. Environment
- OS: Arch Linux x86_64 | CPU: Intel Core i7-8550U | RAM: 12 GB
- Exact Python dependencies: see requirements.txt

## 2. Exact Commands to Reproduce All Artifacts
1. Verify benchmark simulator integrity:
   python -m unittest discover -s tests -v
   python smoke_test.py

2. Run full 45-instance evaluation (DAQ-TORL baseline + FA-AMORL, 20 episodes/instance):
   python -m src.run_experiments --mode full --workers 7

3. Validate all 45 submission schedules via official external replay:
   python -m benchmark.batch_validate --schedules submission/schedules --output submission/validated_metrics.csv

4. Run matched-budget ablation suite (33 instances x 3 variants + untrained control):
   python -m src.run_experiments --mode ablation --workers 7

5. Run paired statistical tests (Wilcoxon, Holm, 10,000-resample Bootstrap) & generate figures:
   python -m src.analyze_and_plot

6. Run single-instance deterministic inference demo:
   python -m src.infer --instance data/s1_big_tasks500_vms5_ccr1p0_rep1.json --deadlines deadlines/s1_big_tasks500_vms5_ccr1p0_rep1.csv --output submission/demo_schedule.csv
