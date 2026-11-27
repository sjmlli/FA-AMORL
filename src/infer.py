import argparse
import json
from pathlib import Path
from benchmark.core import Workflow, replay_schedule
from src.agent import FAAMORLAgent

def main():
    parser = argparse.ArgumentParser(description="FA-AMORL Deterministic Scheduler")
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--deadlines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    w = Workflow(args.instance, args.deadlines)
    agent = FAAMORLAgent(w, seed=args.seed, verbose=True)
    train_stats = agent.train(episodes=args.episodes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    eval_stats = agent.evaluate(schedule_csv_path=str(args.output), record_audit=True)
    verified = replay_schedule(args.instance, args.deadlines, args.output)

    print("\n=== Deterministic Inference Completed ===")
    print(json.dumps({
        "instance": args.instance.stem,
        "seed": args.seed,
        "episodes": args.episodes,
        "train_time_s": round(train_stats["train_time_s"], 3),
        "infer_time_s": round(eval_stats["infer_time_s"], 3),
        "mean_decision_ms": round(eval_stats["mean_decision_ms"], 3),
        "fork_calls": train_stats["fork_calls"],
        "fork_steps": train_stats["fork_steps"],
        "forecast_mae": round(eval_stats["forecast_mae"], 4),
        "verified_metrics": verified,
    }, indent=2))

if __name__ == "__main__":
    main()
