import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

DEFAULT_DATASET_PATH = Path("evaluation/datasets/rag_cases.json")
DEFAULT_RESULTS_DIR = Path("evaluation/results")


@dataclass
class CaseResult:
    case_id: str
    query: str
    passed: bool

    expected_route: str
    actual_route: str | None
    route_passed: bool

    expected_grounded: bool
    actual_grounded: bool | None
    grounded_passed: bool

    expected_document: str | None
    actual_documents: list[str]
    document_passed: bool

    expected_answer_keywords: list[str]
    missing_answer_keywords: list[str]
    keywords_passed: bool

    latency_ms: float
    status_code: int | None
    error: str | None

    answer: str | None
    retrieval_status: str | None
    route_reason: str | None


def load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must contain a JSON list.")

    return data


def contains_keyword(answer: str, keyword: str) -> bool:
    return keyword.casefold() in answer.casefold()


async def evaluate_case(
    client: httpx.AsyncClient,
    case: dict[str, Any],
) -> CaseResult:
    case_id = str(case["id"])
    query = str(case["query"])

    expected_route = str(case["expected_route"])
    expected_grounded = bool(case["expected_grounded"])
    expected_document = case.get("expected_document")
    expected_keywords = [
        str(keyword) for keyword in case.get("expected_answer_keywords", [])
    ]

    started_at = time.perf_counter()

    try:
        response = await client.post(
            "/chat",
            json={"query": query},
        )

        latency_ms = (time.perf_counter() - started_at) * 1000

        response.raise_for_status()
        payload = response.json()

        actual_route = payload.get("route")
        actual_grounded = payload.get("grounded")
        answer = str(payload.get("answer", ""))

        actual_documents = sorted(
            {
                str(source["filename"])
                for source in payload.get("sources", [])
                if source.get("filename")
            }
        )

        route_passed = actual_route == expected_route
        grounded_passed = actual_grounded == expected_grounded

        if expected_document is None:
            document_passed = True
        else:
            document_passed = expected_document in actual_documents

        missing_keywords = [
            keyword
            for keyword in expected_keywords
            if not contains_keyword(answer, keyword)
        ]
        keywords_passed = not missing_keywords

        passed = all(
            [
                route_passed,
                grounded_passed,
                document_passed,
                keywords_passed,
            ]
        )

        return CaseResult(
            case_id=case_id,
            query=query,
            passed=passed,
            expected_route=expected_route,
            actual_route=actual_route,
            route_passed=route_passed,
            expected_grounded=expected_grounded,
            actual_grounded=actual_grounded,
            grounded_passed=grounded_passed,
            expected_document=expected_document,
            actual_documents=actual_documents,
            document_passed=document_passed,
            expected_answer_keywords=expected_keywords,
            missing_answer_keywords=missing_keywords,
            keywords_passed=keywords_passed,
            latency_ms=round(latency_ms, 2),
            status_code=response.status_code,
            error=None,
            answer=answer,
            retrieval_status=payload.get("retrieval_status"),
            route_reason=payload.get("route_reason"),
        )

    except Exception as exc:
        latency_ms = (time.perf_counter() - started_at) * 1000

        return CaseResult(
            case_id=case_id,
            query=query,
            passed=False,
            expected_route=expected_route,
            actual_route=None,
            route_passed=False,
            expected_grounded=expected_grounded,
            actual_grounded=None,
            grounded_passed=False,
            expected_document=expected_document,
            actual_documents=[],
            document_passed=False,
            expected_answer_keywords=expected_keywords,
            missing_answer_keywords=expected_keywords,
            keywords_passed=False,
            latency_ms=round(latency_ms, 2),
            status_code=None,
            error=str(exc),
            answer=None,
            retrieval_status=None,
            route_reason=None,
        )


def safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0

    return round(numerator / denominator, 4)


def build_summary(
    results: list[CaseResult],
) -> dict[str, Any]:
    total = len(results)
    passed = sum(result.passed for result in results)

    route_passed = sum(result.route_passed for result in results)
    grounded_passed = sum(result.grounded_passed for result in results)
    document_passed = sum(result.document_passed for result in results)
    keywords_passed = sum(result.keywords_passed for result in results)

    average_latency_ms = (
        round(
            sum(result.latency_ms for result in results) / total,
            2,
        )
        if total
        else 0.0
    )

    return {
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": total - passed,
        "pass_rate": safe_ratio(passed, total),
        "route_accuracy": safe_ratio(route_passed, total),
        "grounded_accuracy": safe_ratio(grounded_passed, total),
        "document_hit_rate": safe_ratio(document_passed, total),
        "answer_keyword_accuracy": safe_ratio(keywords_passed, total),
        "average_latency_ms": average_latency_ms,
    }


def print_results(
    results: list[CaseResult],
    summary: dict[str, Any],
) -> None:
    print("\nEvaluation results")
    print("=" * 80)

    for result in results:
        status = "PASS" if result.passed else "FAIL"

        print(f"[{status}] {result.case_id} ({result.latency_ms:.2f} ms)")

        if not result.passed:
            if not result.route_passed:
                print(
                    "  Route: "
                    f"expected={result.expected_route}, "
                    f"actual={result.actual_route}"
                )

            if not result.grounded_passed:
                print(
                    "  Grounded: "
                    f"expected={result.expected_grounded}, "
                    f"actual={result.actual_grounded}"
                )

            if not result.document_passed:
                print(
                    "  Document: "
                    f"expected={result.expected_document}, "
                    f"actual={result.actual_documents}"
                )

            if not result.keywords_passed:
                print(f"  Missing keywords: {result.missing_answer_keywords}")

            if result.error:
                print(f"  Error: {result.error}")

    print("\nSummary")
    print("=" * 80)

    for key, value in summary.items():
        print(f"{key}: {value}")


def save_report(
    dataset_path: Path,
    base_url: str,
    results: list[CaseResult],
    summary: dict[str, Any],
    results_dir: Path,
) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_path = results_dir / f"evaluation_{timestamp}.json"

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": str(dataset_path),
        "base_url": base_url,
        "summary": summary,
        "cases": [asdict(result) for result in results],
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return output_path


async def run_evaluation(
    dataset_path: Path,
    base_url: str,
    timeout_seconds: float,
) -> tuple[list[CaseResult], dict[str, Any]]:
    dataset = load_dataset(dataset_path)

    timeout = httpx.Timeout(timeout_seconds)

    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        timeout=timeout,
    ) as client:
        results = []

        for case in dataset:
            result = await evaluate_case(client, case)
            results.append(result)

    return results, build_summary(results)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the LangGraph RAG assistant.",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
    )

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
    )

    parser.add_argument(
        "--allow-failures",
        action="store_true",
        help="Exit with status 0 even if evaluation cases fail.",
    )

    return parser.parse_args()


async def async_main() -> int:
    arguments = parse_arguments()

    results, summary = await run_evaluation(
        dataset_path=arguments.dataset,
        base_url=arguments.base_url,
        timeout_seconds=arguments.timeout,
    )

    print_results(results, summary)

    output_path = save_report(
        dataset_path=arguments.dataset,
        base_url=arguments.base_url,
        results=results,
        summary=summary,
        results_dir=DEFAULT_RESULTS_DIR,
    )

    print(f"\nReport saved to: {output_path}")

    if summary["failed_cases"] > 0 and not arguments.allow_failures:
        return 1

    return 0


def main() -> None:
    exit_code = asyncio.run(async_main())
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
