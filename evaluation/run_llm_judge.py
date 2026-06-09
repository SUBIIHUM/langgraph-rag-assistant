import argparse
import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from deepeval.metrics import GEval
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

DEFAULT_DATASET = Path("evaluation/datasets/rag_cases.json")
DEFAULT_RESULTS_DIR = Path("evaluation/results")


@dataclass
class JudgeResult:
    case_id: str
    passed: bool
    score: float
    reason: str | None
    answer: str
    expected_output: str
    error: str | None


def load_dataset(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Dataset must be a JSON list.")

    return data


def create_judge(
    model_name: str,
    ollama_base_url: str,
    threshold: float,
) -> GEval:
    judge_model = OllamaModel(
        model=model_name,
        base_url=ollama_base_url,
        temperature=0,
    )

    return GEval(
        name="Answer correctness",
        criteria=(
            "Determine whether the actual output is factually correct and "
            "semantically consistent with the expected output. Do not require "
            "identical wording. Ignore source citations and formatting. "
            "A statement that information was not found, is unavailable, or "
            "is insufficient should be treated as equivalent to an expected "
            "statement that the indexed documents do not contain that information. "
            "Do not penalize a concise answer when it contains all facts directly "
            "requested by the user."
        ),
        evaluation_steps=[
            "Identify the facts directly requested by the user.",
            "Identify the essential facts in the expected output.",
            "Ignore citations, source labels, page numbers, and formatting.",
            "Check whether the actual output contains the requested essential facts.",
            "Treat semantically equivalent refusal or insufficient-information "
            "statements as correct.",
            "Penalize contradictions, unsupported claims, and missing requested facts.",
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=threshold,
        model=judge_model,
    )


async def get_agent_answer(
    client: httpx.AsyncClient,
    query: str,
) -> str:
    response = await client.post(
        "/chat",
        json={"query": query},
    )
    response.raise_for_status()

    payload = response.json()
    return str(payload["answer"])


async def evaluate_case(
    client: httpx.AsyncClient,
    metric: GEval,
    case: dict[str, Any],
) -> JudgeResult:
    case_id = str(case["id"])
    query = str(case["query"])
    expected_output = str(case["expected_output"])

    try:
        answer = await get_agent_answer(client, query)

        test_case = LLMTestCase(
            input=query,
            actual_output=answer,
            expected_output=expected_output,
        )

        await metric.a_measure(test_case)

        score = float(metric.score or 0.0)
        reason = metric.reason

        return JudgeResult(
            case_id=case_id,
            passed=bool(metric.is_successful()),
            score=round(score, 4),
            reason=reason,
            answer=answer,
            expected_output=expected_output,
            error=None,
        )

    except Exception as exc:
        return JudgeResult(
            case_id=case_id,
            passed=False,
            score=0.0,
            reason=None,
            answer="",
            expected_output=expected_output,
            error=str(exc),
        )


def save_report(
    results: list[JudgeResult],
    model_name: str,
    threshold: float,
) -> Path:
    DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = DEFAULT_RESULTS_DIR / f"llm_judge_{timestamp}.json"

    passed = sum(result.passed for result in results)
    total = len(results)

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "judge_model": model_name,
        "threshold": threshold,
        "summary": {
            "total_cases": total,
            "passed_cases": passed,
            "failed_cases": total - passed,
            "pass_rate": round(passed / total, 4) if total else 0.0,
            "average_score": (
                round(
                    sum(result.score for result in results) / total,
                    4,
                )
                if total
                else 0.0
            ),
        },
        "cases": [asdict(result) for result in results],
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    return path


async def async_main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--ollama-base-url",
        default="http://127.0.0.1:11434",
    )
    parser.add_argument(
        "--judge-model",
        default="qwen2.5:7b",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
    )
    parser.add_argument(
        "--allow-failures",
        action="store_true",
    )
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    metric = create_judge(
        model_name=args.judge_model,
        ollama_base_url=args.ollama_base_url,
        threshold=args.threshold,
    )

    results: list[JudgeResult] = []

    async with httpx.AsyncClient(
        base_url=args.base_url,
        timeout=180.0,
    ) as client:
        for case in dataset:
            result = await evaluate_case(
                client=client,
                metric=metric,
                case=case,
            )
            results.append(result)

            status = "PASS" if result.passed else "FAIL"
            print(f"[{status}] {result.case_id}: score={result.score:.4f}")

            if result.reason:
                print(f"  Reason: {result.reason}")

            if result.error:
                print(f"  Error: {result.error}")

    report_path = save_report(
        results=results,
        model_name=args.judge_model,
        threshold=args.threshold,
    )

    passed = sum(result.passed for result in results)

    average_score = (
        sum(result.score for result in results) / len(results) if results else 0.0
    )

    print("\nSummary")
    print("=" * 80)
    print(f"Total: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(results) - passed}")
    print(f"Average score: {average_score:.4f}")
    print(f"Report: {report_path}")

    if passed != len(results) and not args.allow_failures:
        return 1

    return 0


def main() -> None:
    sys.exit(asyncio.run(async_main()))


if __name__ == "__main__":
    main()
