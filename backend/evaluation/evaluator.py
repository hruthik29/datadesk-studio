import json
from pathlib import Path


def evaluate(pipeline, cases):
    results = []
    for case in cases:
        response = pipeline.query(
            case["question"],
            session_id="evaluation",
            active_file=case.get("active_file"),
        )
        filenames = {source.get("filename") for source in response.get("sources", [])}
        expected_source = case.get("expected_source")
        expected_terms = [term.lower() for term in case.get("expected_terms", [])]
        answer = response.get("answer", "")
        source_hit = expected_source in filenames
        results.append({
            "question": case["question"],
            "route_correct": response.get("route") == case.get("expected_route"),
            "retrieval_precision": 1.0 / max(len(filenames), 1) if source_hit else 0.0,
            "retrieval_recall": 1.0 if source_hit else 0.0,
            "citation_correct": source_hit,
            "grounded": not filenames or all(
                source.get("citation") for source in response.get("sources", [])
            ),
            "response_quality": (
                sum(term in answer.lower() for term in expected_terms) / len(expected_terms)
                if expected_terms else float(bool(answer))
            ),
            "has_answer": bool(answer),
            "source_count": len(filenames),
        })
    report = {
        "case_count": len(results),
        "route_accuracy": sum(item["route_correct"] for item in results) / max(len(results), 1),
        "retrieval_precision": sum(item["retrieval_precision"] for item in results) / max(len(results), 1),
        "retrieval_recall": sum(item["retrieval_recall"] for item in results) / max(len(results), 1),
        "citation_accuracy": sum(item["citation_correct"] for item in results) / max(len(results), 1),
        "groundedness": sum(item["grounded"] for item in results) / max(len(results), 1),
        "response_quality": sum(item["response_quality"] for item in results) / max(len(results), 1),
        "results": results,
    }
    return report


def load_cases(path=None):
    target = Path(path) if path else Path(__file__).with_name("test_cases.json")
    return json.loads(target.read_text(encoding="utf-8"))


def write_report(report, path):
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
