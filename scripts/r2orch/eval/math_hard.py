#!/usr/bin/env python3
"""MATH-Hard answer check: the submitted expression is compared with the reference by Math-Verify 0.8.0
(LaTeX parsing only, strict comparison, 5 s per comparison).  Used by score_answers.py.

``check(prompt, reference, prediction)`` returns (passed, detail).  The answer is read from the submission alone:
its last \\boxed{...}, else the text after its last "answer is" / "answer:", else the whole submission.  A
submission that still contains prose is not accepted: an answer in words must be given as the reference gives it
(\\text{...}).  Three cases are handled around Math-Verify: numerals written in a base (101_2) are compared as
(base, value); when the problem asks for a vector, a tuple, an angle-bracket list or "v = ..." is read as that
vector; and a lone i is also read as the imaginary unit when the reference is a constant.  The comparison runs in
a child process because Math-Verify's time limit uses SIGALRM; a comparison that crashes or exceeds 20 s raises
instead of scoring 0.  This file has no command line of its own: run score_answers.py.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys

TIMEOUT_S = 20.0
ALLOWED_WORDS = {"sqrt", "sin", "cos", "tan", "log", "ln", "exp", "pi", "infty"}


def boxed_answers(text: str) -> list[str]:
    answers = []
    for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        start = match.end()
        depth = 1
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    answers.append(text[start:index].strip())
                    break
    return answers


def extract_math_answer(raw: str) -> str:
    text = str(raw or "").strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[len("```json"):-3].strip()
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        value = payload.get("answer", payload.get("final_answer"))
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            text = str(value).strip()
        else:
            return text
    answers = boxed_answers(text)
    if answers:
        return answers[-1]
    declarations = re.findall(
        r"(?:final\s+answer|answer|答案)\s*(?:is\s+|[:=：]\s*)([^\n\r]+)", text, flags=re.IGNORECASE
    )
    if declarations:
        text = declarations[-1].strip()
    for opening, closing in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if text.startswith(opening) and text.endswith(closing):
            text = text[len(opening):-len(closing)].strip()
            break
    return text


def _requested_vector_variable(prompt: str) -> str | None:
    queries = re.findall(
        r"(?:find|determine|give)\s+(?:the\s+vector\s+)?\$?\\(?:mathbf|vec|boldsymbol)\{([a-zA-Z])\}", prompt, re.I
    )
    return queries[-1] if queries else None


def _radix_literal(text: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"(-?)([0-9A-Fa-f]+)_\{?(\d+)\}?", text.strip())
    if not match:
        return None
    base = int(match[3])
    if not 2 <= base <= 16:
        return None
    try:
        return base, int(match[1] + match[2], base)
    except ValueError:
        return None


def compare(gold: str, candidate: str, vector_requested: bool = False, requested_variable: str | None = None) -> dict:
    from math_verify import LatexExtractionConfig, parse, verify
    from sympy import Matrix, MatrixBase, Tuple

    # The LaTeX parser drops numeric subscripts: numerals written in a base are compared as (base, value).
    gold_radix, candidate_radix = _radix_literal(gold), _radix_literal(candidate)
    if gold_radix is not None or candidate_radix is not None:
        return {"passed": gold_radix is not None and gold_radix == candidate_radix, "detail": "radix_literal_comparison"}
    config = [LatexExtractionConfig()]
    expected = parse(f"${gold}$", extraction_config=config, fallback_mode="no_fallback")
    vector_gold = False
    if vector_requested and len(expected) == 1 and isinstance(expected[0], MatrixBase):
        vector_gold = 1 in expected[0].shape
    normalization = []
    if vector_gold:
        if "=" in candidate:
            prefix, _, expression = candidate.partition("=")
            variable = re.sub(r"\\(?:mathbf|vec|boldsymbol)\{([a-zA-Z])\}", r"\1", prefix).strip()
            if requested_variable and variable == requested_variable and "=" not in expression:
                candidate = expression.strip()
                normalization.append("requested_vector_assignment")
        if candidate.startswith(r"\left\langle") and candidate.endswith(r"\right\rangle"):
            candidate = "(" + candidate[len(r"\left\langle"):-len(r"\right\rangle")] + ")"
            normalization.append("angle_vector_to_tuple")
        elif candidate.startswith(r"\langle") and candidate.endswith(r"\rangle"):
            candidate = "(" + candidate[len(r"\langle"):-len(r"\rangle")] + ")"
            normalization.append("angle_vector_to_tuple")
        elif candidate.startswith("<") and candidate.endswith(">"):
            candidate = "(" + candidate[1:-1] + ")"
            normalization.append("angle_vector_to_tuple")
        elif candidate.startswith("[") and candidate.endswith("]"):
            candidate = "(" + candidate[1:-1] + ")"
            normalization.append("bracket_vector_to_tuple")
    actual = parse(f"${candidate}$", extraction_config=config, fallback_mode="no_fallback")
    if vector_gold and len(actual) == 1 and isinstance(actual[0], Tuple):
        values = list(actual[0])
        if len(values) == expected[0].rows * expected[0].cols and all(
            not isinstance(value, (MatrixBase, Tuple)) and not getattr(value, "is_Set", False) for value in values
        ):
            actual = [Matrix(expected[0].rows, expected[0].cols, values)]
            normalization.append("ordered_components_to_vector")
    if not expected:
        raise ValueError("unparseable_reference_answer")
    if not actual:
        return {"passed": False, "detail": "unparseable_prediction"}
    passed = verify(expected, actual, strict=True, timeout_seconds=5)
    detail = "math_verify_0.8.0; strict=True; float_rounding=6"
    detail += ";expected_type=" + type(expected[0]).__name__ + ";actual_type=" + type(actual[0]).__name__
    if normalization:
        detail += ";" + ",".join(normalization)
    if not passed:
        expected_symbols = set().union(*(getattr(value, "free_symbols", set()) for value in expected))
        actual_symbols = set().union(*(getattr(value, "free_symbols", set()) for value in actual))
        # A bare i is parsed as a symbol.  When the reference is a constant and i is the submission's only free
        # symbol, it is also read as the imaginary unit.
        if not expected_symbols and actual_symbols and all(symbol.name == "i" for symbol in actual_symbols):
            from sympy import I

            converted = [value.xreplace({symbol: I for symbol in actual_symbols}) for value in actual]
            passed = verify(expected, converted, strict=True, timeout_seconds=5)
            if passed:
                detail += ";constant_answer_imaginary_unit_i"
    return {"passed": bool(passed), "detail": detail}


def check(prompt: str, reference: str, prediction: str) -> tuple[bool, str]:
    gold = extract_math_answer(str(reference))
    candidate = extract_math_answer(prediction)
    if not gold:
        raise ValueError("MATH-Hard reference answer is empty")
    if not candidate:
        return False, "empty_prediction"
    visible = re.sub(r"\\text\{[^{}]*\}|\\begin\{[^{}]*\}|\\end\{[^{}]*\}|\\[a-zA-Z]+", " ", candidate)
    if any(word not in ALLOWED_WORDS for word in re.findall(r"[a-zA-Z]{2,}", visible)):
        return False, "prediction_contains_prose_or_ambiguity"
    request = {
        "gold": gold,
        "candidate": candidate,
        "vector_requested": bool(re.search(r"\bvector(?:s)?\b|向量", prompt, re.I)),
        "requested_variable": _requested_vector_variable(prompt),
    }
    try:
        completed = subprocess.run(
            [sys.executable, __file__], input=json.dumps(request),
            capture_output=True, text=True, timeout=TIMEOUT_S, check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("MATH-Hard comparison timed out") from error
    if completed.returncode:
        raise RuntimeError(f"MATH-Hard comparison failed: {completed.stderr[-1000:]}")
    result = json.loads(completed.stdout)
    return bool(result["passed"]), result["detail"]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit(__doc__)
    payload = json.load(sys.stdin)
    print(json.dumps(compare(
        payload["gold"], payload["candidate"], payload.get("vector_requested", False), payload.get("requested_variable")
    )))
