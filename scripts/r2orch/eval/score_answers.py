#!/usr/bin/env python3
"""Answer scoring of the text benchmarks: question answering, multiple choice, math and MBPP+.

  score_answers.py --tasks data/r2orch/test/ood/musique.jsonl --predictions PRED.jsonl [--out scores.jsonl]
                   [--python ENVS/evalplus/bin/python]

PRED.jsonl has one line per task: {"task_id": ..., "output": <the answer the graph submitted>}.  A task without a
line scores 0.  The metric follows the task file (IID and held-out files: field ``verifier``; OOD files: ``kind``):

  HotpotQA, NQ-Open       answer exact match (r2orch.benchmark_scoring, the reward used in training)
  MedQA, GPQA Diamond     the option letter of the reply equals the correct letter
  AIME                    the integer of the reply equals the reference
  MBPP+                   all tests pass (--python: the interpreter with evalplus)
  TriviaQA                exact match with any alias after the TriviaQA authors' normalization; token F1 is also given
  MuSiQue                 exact match with the answer or an alias after the MuSiQue authors' normalization; token F1
  MATH-Hard               the submitted expression is equivalent to the reference by Math-Verify 0.8.0; a
                          submission that still contains prose is not accepted (math_hard.py)

ALFWorld, WebShop and SWE-Bench Verified are scored by their environments: the ALFWorld episode result,
webshop_score.py and swe_bench.py.
"""
from __future__ import annotations

import argparse
import json
import re
import string
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import math_hard  # noqa: E402
from r2orch.benchmark_scoring import BENCHMARK_VERIFIERS, benchmark_score  # noqa: E402
from r2orch.observability import TaskSpec  # noqa: E402

METRIC = {
    "qa_exact_match": "Ans EM",
    "letter_choice": "Acc.",
    "integer_answer": "Acc.",
    "mbppplus_tests": "Pass@1",
    "triviaqa": "Ans EM",
    "musique": "Ans EM",
    "math_hard": "Acc.",
    "gpqa_diamond": "Acc.",
}
TRIVIAQA_PUNCTUATION = frozenset(string.punctuation + "‘’´`")
MUSIQUE_PUNCTUATION = frozenset(string.punctuation)


def normalize_triviaqa(value: str) -> str:
    lowered = str(value).replace("_", " ").lower()
    plain = "".join(" " if char in TRIVIAQA_PUNCTUATION else char for char in lowered)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", plain).split()).strip()


def normalize_musique(value: str) -> str:
    lowered = str(value).lower()
    plain = "".join(char for char in lowered if char not in MUSIQUE_PUNCTUATION)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", plain).split()).strip()


def triviaqa_scores(prediction: str, references: list[str]) -> dict[str, float]:
    result = {"em": 0.0, "f1": 0.0}
    predicted = normalize_triviaqa(prediction)
    predicted_tokens = predicted.split()
    for reference in references:
        gold = normalize_triviaqa(reference)
        gold_tokens = gold.split()
        result["em"] = max(result["em"], float(predicted == gold))
        common = sum((Counter(predicted_tokens) & Counter(gold_tokens)).values())
        if common:
            precision, recall = common / len(predicted_tokens), common / len(gold_tokens)
            result["f1"] = max(result["f1"], 2 * precision * recall / (precision + recall))
    return result


def musique_scores(prediction: str, references: list[str]) -> dict[str, float]:
    result = {"em": 0.0, "f1": 0.0}
    predicted = normalize_musique(prediction)
    predicted_tokens = predicted.split()
    for reference in references:
        gold = normalize_musique(reference)
        gold_tokens = gold.split()
        result["em"] = max(result["em"], float(predicted == gold))
        if not predicted_tokens or not gold_tokens:
            result["f1"] = max(result["f1"], float(predicted_tokens == gold_tokens))
            continue
        common = sum((Counter(predicted_tokens) & Counter(gold_tokens)).values())
        if common:
            precision, recall = common / len(predicted_tokens), common / len(gold_tokens)
            result["f1"] = max(result["f1"], 2 * precision * recall / (precision + recall))
    return result


def task_key(row: dict) -> str:
    return row["id"] if "verifier" in row else row["task_id"]


def metric_key(row: dict) -> str:
    key = row["verifier"] if "verifier" in row else row["kind"]
    if key not in METRIC:
        raise SystemExit(f"{key}: scored by its environment, not by score_answers.py")
    return key


def score_row(row: dict, output: str, python: str) -> dict:
    key = metric_key(row)
    if key in BENCHMARK_VERIFIERS:
        answers = row.get("target_answers")
        reference = (answers[0] if len(answers) == 1 else answers) if answers else row.get("reference")
        task = TaskSpec(row["id"], row["prompt"], reference, row.get("task_type", "general"), row.get("metadata", {}))
        return {"score": benchmark_score(key, output, task, python=python)}
    if key == "triviaqa":
        scores = triviaqa_scores(output, row["answers"])
        return {"score": scores["em"], "f1": scores["f1"]}
    if key == "musique":
        scores = musique_scores(output, row["answers"])
        return {"score": scores["em"], "f1": scores["f1"]}
    if key == "math_hard":
        passed, detail = math_hard.check(row["prompt"], row["answer"], output)
        return {"score": float(passed), "detail": detail}
    task = TaskSpec(row["task_id"], row["prompt"], row["answer"], metadata={"options": row["options"]})
    return {"score": benchmark_score("letter_choice", output, task)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="write one line per task: task id, score, details")
    parser.add_argument("--python", default=sys.executable, help="interpreter that runs the MBPP+ tests (evalplus)")
    args = parser.parse_args()

    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    keys = {metric_key(row) for row in tasks}
    if len(keys) != 1:
        raise SystemExit(f"{args.tasks}: one benchmark per file, found {sorted(keys)}")
    known = {task_key(row) for row in tasks}
    outputs: dict[str, str] = {}
    for number, line in enumerate(args.predictions.read_text().splitlines(), 1):
        if not line.strip():
            continue
        prediction = json.loads(line)
        if prediction["task_id"] not in known:
            raise SystemExit(f"{args.predictions}:{number}: {prediction['task_id']} is not a task of {args.tasks}")
        if prediction["task_id"] in outputs:
            raise SystemExit(f"{args.predictions}:{number}: second prediction for {prediction['task_id']}")
        output = prediction.get("output")
        outputs[prediction["task_id"]] = "" if output is None else str(output)

    results = []
    for row in tasks:
        output = outputs.get(task_key(row), "")
        result = score_row(row, output, args.python) if output.strip() else {"score": 0.0, "detail": "no_answer"}
        results.append({"task_id": task_key(row), **result})
    score = 100.0 * sum(result["score"] for result in results) / len(results)
    answered = sum(bool(output.strip()) for output in outputs.values())
    line = f"{args.tasks.name}  tasks {len(results)}  answered {answered}  {METRIC[keys.pop()]} {score:.2f}"
    if any("f1" in result for result in results):
        line += f"  F1 {100.0 * sum(result.get('f1', 0.0) for result in results) / len(results):.2f}"
    print(line)
    if args.out is not None:
        args.out.write_text("".join(json.dumps(result, ensure_ascii=False) + "\n" for result in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
