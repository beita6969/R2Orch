#!/usr/bin/env python3
"""WebShop: success rate of one evaluation run from the episode log of webshop_env.py.

  webshop_score.py --episodes episodes.jsonl [--tasks data/r2orch/test/ood/webshop.jsonl] [--max-actions 16]
                   [--out summary.json]

Rule: a task succeeds only if the agent bought a product (click[Buy Now]) within the action limit and the reward
the environment returned for the purchase equals 1.  A task whose episode ended at the action limit, or that has
no finished episode in the log, made no purchase: reward 0, not a success.  The success rate is successes / tasks;
the score is the mean reward x 100.  An episode with more actions than the limit or recorded under another limit,
a second episode of the same task, or episodes of different simulator seeds stop the scoring: one log holds one run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TASKS = REPO / "data/r2orch/test/ood/webshop.jsonl"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument("--max-actions", type=int, default=16)
    parser.add_argument("--out", type=Path, help="write the summary and the per-task results as JSON")
    args = parser.parse_args()

    tasks = [row["task_id"] for row in rows(args.tasks)]
    episodes: dict[str, dict] = {}
    for number, episode in enumerate(rows(args.episodes), 1):
        task_id = episode["task_id"]
        if task_id not in tasks:
            raise SystemExit(f"{args.episodes}:{number}: {task_id} is not a task of {args.tasks}")
        if task_id in episodes:
            raise SystemExit(f"{args.episodes}:{number}: second episode of {task_id}")
        if episode["max_actions"] != args.max_actions:
            raise SystemExit(f"{args.episodes}:{number}: recorded under a limit of {episode['max_actions']} actions")
        if episode["steps"] > args.max_actions or episode["steps"] != len(episode["actions"]):
            raise SystemExit(f"{args.episodes}:{number}: {episode['steps']} actions, limit {args.max_actions}")
        if episode["purchased"] != (episode["termination"] == "purchase"):
            raise SystemExit(f"{args.episodes}:{number}: purchase flag and termination disagree")
        episodes[task_id] = episode

    seeds = sorted({episode["seed"] for episode in episodes.values()})
    if len(seeds) > 1:
        raise SystemExit(f"{args.episodes}: episodes of different simulator seeds {seeds}")
    results = {}
    for task_id in tasks:
        episode = episodes.get(task_id)
        purchased = bool(episode and episode["purchased"])
        reward = min(1.0, max(0.0, float(episode["reward"]))) if purchased else 0.0
        results[task_id] = {
            "purchased": purchased,
            "reward": reward,
            "steps": episode["steps"] if episode else None,
            "success": purchased and reward >= 1.0,
        }
    successes = sum(result["success"] for result in results.values())
    summary = {
        "benchmark": "webshop",
        "rule": "success = purchase within the action limit and environment reward equal to 1",
        "max_actions": args.max_actions,
        "seed": seeds[0] if seeds else None,
        "tasks": len(tasks),
        "episodes": len(episodes),
        "purchases": sum(result["purchased"] for result in results.values()),
        "successes": successes,
        "success_rate": 100.0 * successes / len(tasks),
        "score": 100.0 * sum(result["reward"] for result in results.values()) / len(tasks),
        "results": results,
    }
    print(f"WebShop  tasks {summary['tasks']}  purchases {summary['purchases']}  successes {successes}  "
          f"success rate {summary['success_rate']:.2f}%  score {summary['score']:.2f}")
    if args.out is not None:
        args.out.write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
