#!/usr/bin/env python3
"""SWE-Bench Verified: score patches with the official SWE-bench Docker harness.

  swe_bench.py run   --predictions PRED.jsonl [--work runs/eval/swe_bench] [--run-id r2orch] [--dry-run]
  swe_bench.py score --predictions PRED.jsonl [--work runs/eval/swe_bench] [--run-id r2orch] [--out summary.json]

PRED.jsonl is the harness's own format, one line per instance:
{"instance_id": ..., "model_name_or_path": ..., "model_patch": "<unified diff>"}.

``run`` calls ``python -m swebench.harness.run_evaluation`` with the settings of configs/eval/swe_bench.toml on the
128 instances of data/r2orch/test/ood/swe_bench_verified.jsonl: every patch is applied in the official image of its
instance and the repository's tests run inside the container.  It then scores the run.  ``score`` reads the
report.json the harness wrote for each instance.

Rule: an instance is Resolved only if the patch applied and every FAIL_TO_PASS and every PASS_TO_PASS test passed,
as judged by the harness (its RESOLVED_FULL status: no test of either list is reported as failing).  An instance
with no prediction, an empty patch, or no report (the patch did not apply, the image or the tests failed to run,
or the tests exceeded the time limit) is not resolved.  The rate is resolved / 128.

Checks: the patch the harness evaluated (patch.diff in the instance's log directory) must be the patch of the
predictions file, so a report left by an earlier run with the same run id cannot be scored for a new patch; the
verdict read from the per-test lists must equal the harness's ``resolved`` flag; and if no submitted patch has a
report at all (Docker or the images did not work), scoring stops instead of printing a rate of zero.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs/eval/swe_bench.toml"
# swebench.harness.constants: RUN_EVALUATION_LOG_DIR / <run id> / <model> / <instance id> / LOG_REPORT
LOG_DIR = Path("logs/run_evaluation")
REPORT = "report.json"
PATCH = "patch.diff"
FIELDS = ("instance_id", "model_name_or_path", "model_patch")


def test_instances(config: dict) -> list[str]:
    path = REPO / config["tasks"]["file"]
    ids = [json.loads(line)["source_id"] for line in path.read_text().splitlines() if line.strip()]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: duplicate instance ids")
    return ids


def load_predictions(path: Path, ids: list[str]) -> dict[str, dict]:
    predictions: dict[str, dict] = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [field for field in FIELDS if field not in row]
        if missing:
            raise SystemExit(f"{path}:{number}: missing {', '.join(missing)}")
        if row["instance_id"] in predictions:
            raise SystemExit(f"{path}:{number}: second prediction for {row['instance_id']}")
        predictions[row["instance_id"]] = row
    unknown = sorted(set(predictions) - set(ids))
    if unknown:
        raise SystemExit(f"{path}: {len(unknown)} predictions are not test instances, e.g. {unknown[0]}")
    if len({row["model_name_or_path"] for row in predictions.values()}) > 1:
        raise SystemExit(f"{path}: use one model_name_or_path per file")
    return predictions


def harness_command(config: dict, ids: list[str], predictions: Path, run_id: str) -> list[str]:
    harness = config["harness"]
    return [
        sys.executable, "-m", "swebench.harness.run_evaluation",
        "--dataset_name", harness["dataset_name"],
        "--split", harness["split"],
        "--predictions_path", str(predictions),
        "--max_workers", str(harness["max_workers"]),
        "--timeout", str(harness["timeout_s"]),
        "--open_file_limit", str(harness["open_file_limit"]),
        "--cache_level", harness["cache_level"],
        "--namespace", harness["namespace"],
        "--instance_image_tag", harness["instance_image_tag"],
        "--run_id", run_id,
        "--instance_ids", *ids,
    ]


def resolved_by_rule(report: dict) -> bool:
    tests = report.get("tests_status")
    if not report.get("patch_successfully_applied") or not tests:
        return False
    return not tests["FAIL_TO_PASS"]["failure"] and not tests["PASS_TO_PASS"]["failure"]


def instance_log(work: Path, run_id: str, prediction: dict) -> Path:
    return work / LOG_DIR / run_id / prediction["model_name_or_path"].replace("/", "__") / prediction["instance_id"]


def check_evaluated_patch(log: Path, prediction: dict) -> None:
    patch = log / PATCH
    if not patch.is_file():
        raise SystemExit(f"{log}: a report without {PATCH}; run again with a new --run-id")
    with patch.open(newline="") as handle:
        if handle.read() != prediction["model_patch"]:
            raise SystemExit(f"{log}: the report belongs to a different patch; run again with a new --run-id")


def verdict(work: Path, run_id: str, instance_id: str, prediction: dict | None) -> str:
    if prediction is None:
        return "no_prediction"
    if prediction["model_patch"] in ("", None):
        return "empty_patch"
    log = instance_log(work, run_id, prediction)
    path = log / REPORT
    if not path.is_file():
        return "no_report"
    check_evaluated_patch(log, prediction)
    report = json.loads(path.read_text())[instance_id]
    resolved = resolved_by_rule(report)
    if resolved != bool(report["resolved"]):
        raise SystemExit(f"{path}: the per-test lists give resolved={resolved}, the harness says {report['resolved']}")
    return "resolved" if resolved else "unresolved"


def score(config: dict, predictions: dict[str, dict], work: Path, run_id: str, out: Path | None) -> dict:
    ids = test_instances(config)
    verdicts = {instance_id: verdict(work, run_id, instance_id, predictions.get(instance_id)) for instance_id in ids}
    counts = {name: sum(value == name for value in verdicts.values())
              for name in ("resolved", "unresolved", "no_report", "empty_patch", "no_prediction")}
    summary = {
        "benchmark": "swe_bench_verified",
        "rule": "resolved = patch applied and all FAIL_TO_PASS and all PASS_TO_PASS tests pass",
        "harness": config["harness"],
        "run_id": run_id,
        "instances": len(ids),
        **counts,
        "resolved_rate": 100.0 * counts["resolved"] / len(ids),
        "verdicts": verdicts,
    }
    models = {row["model_name_or_path"].replace("/", "__") for row in predictions.values()}
    official = work / f"{next(iter(models))}.{run_id}.json" if models else None
    if official is not None and official.is_file():
        listed = set(json.loads(official.read_text())["resolved_ids"])
        ours = {instance_id for instance_id, value in verdicts.items() if value == "resolved"}
        if listed != ours:
            raise SystemExit(f"{official}: resolved_ids differ from the per-instance reports ({len(listed)} vs {len(ours)})")
        summary["harness_summary"] = official.name
    print(f"SWE-Bench Verified  instances {len(ids)}  resolved {counts['resolved']}  "
          f"rate {summary['resolved_rate']:.2f}%")
    print("  " + "  ".join(f"{name} {count}" for name, count in counts.items()))
    evaluated = counts["resolved"] + counts["unresolved"]
    if counts["no_report"] and not evaluated:
        raise SystemExit(f"none of the {counts['no_report']} submitted patches has a harness report under "
                         f"{work / LOG_DIR / run_id}: check Docker and the image namespace before reading this as a score")
    if counts["no_report"]:
        print(f"  {counts['no_report']} patches have no report (not applied, tests not run, or time limit): "
              f"see run_instance.log under {work / LOG_DIR / run_id}")
    if out is not None:
        out.write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "score"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--work", type=Path, default=REPO / "runs/eval/swe_bench",
                        help="directory the harness runs in (it writes logs/run_evaluation/ there)")
    parser.add_argument("--run-id", default="r2orch")
    parser.add_argument("--out", type=Path, help="write the summary and the per-instance verdicts as JSON")
    parser.add_argument("--dry-run", action="store_true", help="run: print the harness command and stop")
    args = parser.parse_args()

    config = tomllib.loads(args.config.read_text())
    ids = test_instances(config)
    predictions_path = args.predictions.resolve()
    predictions = load_predictions(predictions_path, ids)
    work = args.work.resolve()
    if args.command == "run":
        command = harness_command(config, ids, predictions_path, args.run_id)
        if args.dry_run:
            print(shlex.join(command))
            return 0
        for prediction in predictions.values():
            log = instance_log(work, args.run_id, prediction)
            if (log / REPORT).is_file():
                check_evaluated_patch(log, prediction)
        try:
            installed = metadata.version("swebench")
        except metadata.PackageNotFoundError:
            raise SystemExit(f"swebench is not installed: pip install swebench=={config['harness']['version']}") from None
        if installed != config["harness"]["version"]:
            raise SystemExit(f"swebench {installed} is installed, {args.config} pins {config['harness']['version']}")
        work.mkdir(parents=True, exist_ok=True)
        returncode = subprocess.run(command, cwd=work, check=False).returncode
        if returncode:
            raise SystemExit(f"the harness exited with status {returncode}")
    score(config, predictions, work, args.run_id, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
