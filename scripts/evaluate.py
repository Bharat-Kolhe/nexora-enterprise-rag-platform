"""Offline RAGAS evaluation script for Nexora.

Evaluates a running Nexora API instance against eval/dataset.json using OpenRouter
as the evaluator LLM and FastEmbed as evaluator embeddings, then writes measured
results to eval/eval_results.json.

Install evaluation dependencies first:
    pip install -r requirements-dev.txt
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import httpx
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, Faithfulness

try:
    from ragas.metrics import LLMContextPrecisionWithReference as ContextPrecisionMetric
    from ragas.metrics import LLMContextRecall as ContextRecallMetric
except ImportError:  # pragma: no cover - fallback for alternate ragas 0.2.x exports
    from ragas.metrics import ContextPrecision as ContextPrecisionMetric
    from ragas.metrics import ContextRecall as ContextRecallMetric

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings  # noqa: E402


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[max(0, min(index, len(ordered) - 1))]


def run_evaluation(
    *,
    dataset_path: Path,
    output_path: Path,
    api_url: str,
    demo_key: str,
    request_delay_seconds: float,
) -> dict[str, Any]:
    settings = get_settings()
    openrouter_key = (
        settings.openrouter_api_key.get_secret_value()
        if settings.openrouter_api_key
        else ""
    )
    if not openrouter_key:
        raise RuntimeError("OPENROUTER_API_KEY must be configured in environment/.env.")
    if not demo_key:
        raise RuntimeError("DEMO_API_KEY must be configured or passed via --demo-key.")

    cases: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not cases:
        raise RuntimeError(f"Evaluation dataset at {dataset_path} is empty.")

    samples: list[SingleTurnSample] = []
    case_records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    refusal_matches = 0
    total_refusals = 0

    base_url = api_url.rstrip("/")
    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        for idx, case in enumerate(cases):
            if idx > 0 and request_delay_seconds > 0:
                time.sleep(request_delay_seconds)

            headers = {
                "X-Demo-Key": demo_key,
                "X-Department": str(case["department"]),
            }
            payload = {"question": case["question"], "top_k": 4}

            started = time.perf_counter()
            response = client.post("/query", headers=headers, json=payload)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies_ms.append(elapsed_ms)

            response.raise_for_status()
            data = response.json()

            answer = str(data.get("answer", ""))
            retrieved_contexts = [
                str(chunk.get("content", ""))
                for chunk in data.get("retrieved_chunks", [])
                if chunk.get("content")
            ]
            guard_triggered = bool(data.get("hallucination_guard_triggered", False))
            expected_refusal = bool(case.get("expected_refusal", False))

            if guard_triggered:
                total_refusals += 1
            if guard_triggered == expected_refusal:
                refusal_matches += 1

            # Evaluate RAGAS metrics on cases that produced retrieved context.
            if retrieved_contexts:
                samples.append(
                    SingleTurnSample(
                        user_input=str(case["question"]),
                        response=answer,
                        retrieved_contexts=retrieved_contexts,
                        reference=str(case["ground_truth"]),
                    )
                )

            case_records.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "department": case["department"],
                    "expected_refusal": expected_refusal,
                    "hallucination_guard_triggered": guard_triggered,
                    "refusal_behavior_correct": guard_triggered == expected_refusal,
                    "citation_count": len(data.get("citations", [])),
                    "model": data.get("model"),
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

    ragas_scores: dict[str, float | None] = {
        "faithfulness": None,
        "answer_relevancy": None,
        "context_precision": None,
        "context_recall": None,
    }

    if samples:
        evaluator_llm = LangchainLLMWrapper(
            ChatOpenAI(
                model=settings.primary_llm_model,
                api_key=openrouter_key,
                base_url=settings.openrouter_base_url,
                temperature=0.0,
                max_tokens=settings.llm_max_tokens,
            )
        )
        evaluator_embeddings = LangchainEmbeddingsWrapper(
            FastEmbedEmbeddings(model_name=settings.embedding_model)
        )

        metrics = [
            Faithfulness(llm=evaluator_llm),
            AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
            ContextPrecisionMetric(llm=evaluator_llm),
            ContextRecallMetric(llm=evaluator_llm),
        ]
        eval_dataset = EvaluationDataset(samples=samples)
        result = evaluate(dataset=eval_dataset, metrics=metrics)
        df = result.to_pandas()
        for metric_key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
            if metric_key in df.columns:
                valid_vals = [float(v) for v in df[metric_key].dropna().tolist()]
                ragas_scores[metric_key] = (
                    round(statistics.mean(valid_vals), 4) if valid_vals else None
                )

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "conditions": {
            "api_url": base_url,
            "dataset_path": str(dataset_path),
            "dataset_size": len(cases),
            "ragas_evaluated_samples": len(samples),
            "evaluator_llm": settings.primary_llm_model,
            "evaluator_embeddings": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "reranker_score_threshold": settings.reranker_score_threshold,
        },
        "ragas_metrics": ragas_scores,
        "operational_metrics": {
            "mean_latency_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
            "p95_latency_ms": round(_percentile(latencies_ms, 95.0), 2),
            "refusal_rate": round(total_refusals / len(cases), 4),
            "refusal_accuracy": round(refusal_matches / len(cases), 4),
        },
        "cases": case_records,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run offline RAGAS evaluation for Nexora.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "eval" / "dataset.json",
        help="Path to evaluation dataset JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "eval" / "eval_results.json",
        help="Path to write evaluation results JSON.",
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Base URL of the running Nexora API.",
    )
    parser.add_argument(
        "--demo-key",
        default=settings.demo_api_key.get_secret_value() if settings.demo_api_key else "",
        help="X-Demo-Key value (defaults to DEMO_API_KEY from environment).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=12.5,
        help="Delay in seconds between /query calls to respect 5/min rate limits.",
    )
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        api_url=args.api_url,
        demo_key=args.demo_key,
        request_delay_seconds=args.delay,
    )
    print(f"Evaluation complete. Results written to {args.output}")
    print(json.dumps(report["ragas_metrics"], indent=2))
    print(json.dumps(report["operational_metrics"], indent=2))


if __name__ == "__main__":
    main()
