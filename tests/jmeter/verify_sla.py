#!/usr/bin/env python3
"""OliveSmart Apache JMeter JTL Analyzer & CI/CD SLA Quality Gate.

Why this script exists:
Apache JMeter CLI (`jmeter -n`) exits with status code 0 even when 100% of HTTP
samplers fail. This verifier parses the JTL CSV results, separates lightweight API
endpoints from heavy YOLO AI inference endpoints, generates JSON & Markdown reports,
and returns non-zero exit code if error rate or P95 latency violates configured SLAs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(sorted_vals[low])
    weight = rank - low
    return float(sorted_vals[low] * (1.0 - weight) + sorted_vals[high] * weight)


def summarize_samples(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {
            "samples": 0,
            "passed": 0,
            "failed": 0,
            "errorRatePct": 0.0,
            "avgMs": 0.0,
            "minMs": 0.0,
            "p50Ms": 0.0,
            "p90Ms": 0.0,
            "p95Ms": 0.0,
            "p99Ms": 0.0,
            "maxMs": 0.0,
            "throughputRps": 0.0,
        }

    elapsed_list = sorted(float(r["elapsed"]) for r in rows)
    passed = sum(1 for r in rows if r["success"])
    failed = total - passed

    min_ts = min(int(r["timeStamp"]) for r in rows)
    max_end_ts = max(int(r["timeStamp"]) + int(r["elapsed"]) for r in rows)
    duration_sec = max(0.001, (max_end_ts - min_ts) / 1000.0)

    return {
        "samples": total,
        "passed": passed,
        "failed": failed,
        "errorRatePct": round((failed / total) * 100.0, 2),
        "avgMs": round(sum(elapsed_list) / total, 2),
        "minMs": round(elapsed_list[0], 2),
        "p50Ms": round(percentile(elapsed_list, 50), 2),
        "p90Ms": round(percentile(elapsed_list, 90), 2),
        "p95Ms": round(percentile(elapsed_list, 95), 2),
        "p99Ms": round(percentile(elapsed_list, 99), 2),
        "maxMs": round(elapsed_list[-1], 2),
        "throughputRps": round(total / duration_sec, 2),
    }


def evaluate_jtl(
    jtl_path: Path,
    max_error_pct: float = 2.0,
    max_api_p95_ms: float = 1500.0,
    max_ai_p95_ms: float = 30000.0,
    min_samples: int = 10,
) -> dict[str, Any]:
    if not jtl_path.exists():
        raise FileNotFoundError(f"JMeter JTL file not found: {jtl_path}")

    raw_rows: list[dict[str, Any]] = []
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    api_rows: list[dict[str, Any]] = []
    ai_rows: list[dict[str, Any]] = []
    failure_examples: list[str] = []

    with jtl_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            label = (row.get("label") or "UNKNOWN").strip()
            success = str(row.get("success", "")).strip().lower() == "true"
            elapsed = float(row.get("elapsed") or 0.0)
            ts = int(float(row.get("timeStamp") or 0))
            code = str(row.get("responseCode") or "")
            fail_msg = (row.get("failureMessage") or row.get("responseMessage") or "").strip()

            parsed = {
                "label": label,
                "success": success,
                "elapsed": elapsed,
                "timeStamp": ts,
                "responseCode": code,
                "failureMessage": fail_msg,
            }
            raw_rows.append(parsed)
            by_label[label].append(parsed)

            if label.startswith("[AI Inference]"):
                ai_rows.append(parsed)
            else:
                api_rows.append(parsed)

            if not success and len(failure_examples) < 10:
                failure_examples.append(f"{label} -> HTTP {code} ({fail_msg})")

    overall = summarize_samples(raw_rows)
    api_summary = summarize_samples(api_rows)
    ai_summary = summarize_samples(ai_rows)
    endpoints = {label: summarize_samples(items) for label, items in sorted(by_label.items())}

    violations: list[str] = []
    if overall["samples"] < min_samples:
        violations.append(
            f"Insufficient samples executed: {overall['samples']} < minimum required {min_samples}"
        )
    if overall["errorRatePct"] > max_error_pct:
        violations.append(
            f"Overall error rate {overall['errorRatePct']}% exceeds SLA threshold {max_error_pct}%"
        )
    if api_summary["samples"] > 0 and api_summary["p95Ms"] > max_api_p95_ms:
        violations.append(
            f"API/Gateway P95 latency {api_summary['p95Ms']} ms exceeds SLA threshold {max_api_p95_ms} ms"
        )
    if ai_summary["samples"] > 0 and ai_summary["p95Ms"] > max_ai_p95_ms:
        violations.append(
            f"AI Inference P95 latency {ai_summary['p95Ms']} ms exceeds SLA threshold {max_ai_p95_ms} ms"
        )

    return {
        "passed": len(violations) == 0,
        "thresholds": {
            "maxErrorRatePct": max_error_pct,
            "maxApiP95Ms": max_api_p95_ms,
            "maxAiP95Ms": max_ai_p95_ms,
            "minSamples": min_samples,
        },
        "overall": overall,
        "apiTier": api_summary,
        "aiInferenceTier": ai_summary,
        "endpoints": endpoints,
        "violations": violations,
        "failureExamples": failure_examples,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    status_badge = "PASS" if report["passed"] else "FAIL"
    ov = report["overall"]
    lines = [
        f"# OliveSmart JMeter Load Test & SLA Report [{status_badge}]",
        "",
        f"- **Total Samples**: `{ov['samples']}` (`{ov['passed']}` passed, `{ov['failed']}` failed)",
        f"- **Error Rate**: `{ov['errorRatePct']}%` (SLA <= `{report['thresholds']['maxErrorRatePct']}%`)",
        f"- **Throughput**: `{ov['throughputRps']} req/s`",
        f"- **API Tier P95**: `{report['apiTier']['p95Ms']} ms` (SLA <= `{report['thresholds']['maxApiP95Ms']} ms`)",
        f"- **AI Inference Tier P95**: `{report['aiInferenceTier']['p95Ms']} ms` (SLA <= `{report['thresholds']['maxAiP95Ms']} ms`)",
        "",
        "## Per-Endpoint Latency & Reliability",
        "",
        "| Endpoint | Samples | Error % | Avg (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, stats in report["endpoints"].items():
        lines.append(
            f"| `{label}` | {stats['samples']} | {stats['errorRatePct']}% | "
            f"{stats['avgMs']} | {stats['p50Ms']} | {stats['p95Ms']} | {stats['p99Ms']} | {stats['maxMs']} |"
        )

    if report["violations"]:
        lines.extend(["", "## SLA Violations"])
        for v in report["violations"]:
            lines.append(f"- {v}")
    if report["failureExamples"]:
        lines.extend(["", "## Sample Failures"])
        for ex in report["failureExamples"]:
            lines.append(f"- `{ex}`")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Apache JMeter JTL SLA gates for OliveSmart")
    parser.add_argument("--jtl", required=True, help="Path to JMeter results.jtl CSV file")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON SLA summary")
    parser.add_argument("--md-out", default="", help="Optional path to write Markdown SLA summary")
    parser.add_argument("--max-error-pct", type=float, default=2.0, help="Max allowed error percentage")
    parser.add_argument("--max-api-p95-ms", type=float, default=1500.0, help="Max allowed P95 ms for API endpoints")
    parser.add_argument("--max-ai-p95-ms", type=float, default=30000.0, help="Max allowed P95 ms for AI inference")
    parser.add_argument("--min-samples", type=int, default=10, help="Minimum expected executed HTTP samples")
    args = parser.parse_args(argv)

    report = evaluate_jtl(
        Path(args.jtl),
        max_error_pct=args.max_error_pct,
        max_api_p95_ms=args.max_api_p95_ms,
        max_ai_p95_ms=args.max_ai_p95_ms,
        min_samples=args.min_samples,
    )

    md_text = format_markdown_report(report)
    print(md_text)

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text, encoding="utf-8")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
