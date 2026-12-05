import json
import math
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = BASE_DIR / "benchmark_outputs"
GROUND_TRUTH_DIR = BASE_DIR / "ground_truth"
REPORT_DIR = BASE_DIR / "grading_reports"


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(str(value).lower().strip().split())


def normalize_key(key: str | None) -> str:
    if not key:
        return ""
    cleaned = str(key).lower().strip().replace("-", "_").replace(" ", "_")
    return "_".join(part for part in cleaned.split("_") if part)


def token_f1(predicted: str, expected: str) -> float:
    pred_tokens = set(normalize_text(predicted).split())
    exp_tokens = set(normalize_text(expected).split())
    if not pred_tokens and not exp_tokens:
        return 1.0
    if not pred_tokens or not exp_tokens:
        return 0.0
    overlap = len(pred_tokens & exp_tokens)
    precision = overlap / len(pred_tokens)
    recall = overlap / len(exp_tokens)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def bag_of_words_score(predicted: str, expected: str) -> dict:
    """Computes count-aware bag-of-words F1 and cosine similarity on extracted_text."""
    pred_counts = Counter(normalize_text(predicted).split())
    exp_counts = Counter(normalize_text(expected).split())

    if not pred_counts and not exp_counts:
        return {"bow_f1": 1.0, "bow_cosine": 1.0, "bow_overlap": 0, "pred_tokens": 0, "exp_tokens": 0}
    if not pred_counts or not exp_counts:
        return {
            "bow_f1": 0.0,
            "bow_cosine": 0.0,
            "bow_overlap": 0,
            "pred_tokens": sum(pred_counts.values()),
            "exp_tokens": sum(exp_counts.values()),
        }

    # Multiset intersection for repeated words in bag-of-words
    overlap = sum(min(pred_counts[tok], exp_counts[tok]) for tok in (pred_counts.keys() & exp_counts.keys()))
    total_pred = sum(pred_counts.values())
    total_exp = sum(exp_counts.values())

    precision = overlap / total_pred if total_pred else 0.0
    recall = overlap / total_exp if total_exp else 0.0
    bow_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    dot_product = sum(pred_counts[tok] * exp_counts[tok] for tok in (pred_counts.keys() & exp_counts.keys()))
    pred_norm = math.sqrt(sum(c * c for c in pred_counts.values()))
    exp_norm = math.sqrt(sum(c * c for c in exp_counts.values()))
    bow_cosine = (dot_product / (pred_norm * exp_norm)) if (pred_norm and exp_norm) else 0.0

    return {
        "bow_f1": round(bow_f1, 4),
        "bow_cosine": round(bow_cosine, 4),
        "bow_overlap": overlap,
        "pred_tokens": total_pred,
        "exp_tokens": total_exp,
    }


def score_handwriting_and_ink(extraction: dict, truth: dict) -> dict:
    """Pillar 1: Scores handwriting/ink accuracy and penalizes hallucinated text on blank/smudged fields."""
    raw_expected: dict = truth.get("key_values") or {}
    raw_predicted: dict = extraction.get("key_values") or {}

    expected_fields = {normalize_key(k): v for k, v in raw_expected.items() if normalize_key(k)}
    predicted_fields = {normalize_key(k): v for k, v in raw_predicted.items() if normalize_key(k)}

    if not expected_fields:
        return {"score_5": 5.0, "matched_fields": 0, "total_fields": 0, "hallucinations": 0}

    matched = 0.0
    hallucinations = 0
    total = len(expected_fields)

    for key, exp_val in expected_fields.items():
        pred_val = predicted_fields.get(key)
        # Trap check: ground truth expects null/empty (e.g., blank or scribbled area)
        if exp_val is None or normalize_text(str(exp_val)) in {"", "null", "none"}:
            if pred_val is not None and normalize_text(str(pred_val)) not in {"", "null", "none"}:
                hallucinations += 1
            else:
                matched += 1.0
        else:
            if pred_val is not None and normalize_text(str(pred_val)) == normalize_text(str(exp_val)):
                matched += 1.0
            elif pred_val is not None:
                matched += token_f1(str(pred_val), str(exp_val)) * 0.75

    raw_ratio = max(0.0, (matched / total) - (0.25 * hallucinations))
    score_5 = round(min(5.0, raw_ratio * 5.0), 2)

    return {
        "score_5": score_5,
        "matched_fields": round(matched, 2),
        "total_fields": total,
        "hallucinations": hallucinations,
    }


def score_visual_logic(extraction: dict, truth: dict) -> dict:
    """Pillar 2: Scores checkbox/mark detection and stray scribble/noise rejection."""
    expected_marks = {normalize_text(m) for m in (truth.get("checkboxes_and_marks") or []) if normalize_text(m)}
    forbidden_marks = {normalize_text(m) for m in (truth.get("forbidden_marks") or []) if normalize_text(m)}
    predicted_marks = {normalize_text(m) for m in (extraction.get("checkboxes_and_marks") or []) if normalize_text(m)}

    if not expected_marks and not forbidden_marks:
        return {"score_5": 5.0, "true_positives": 0, "expected_count": 0, "false_marks": 0}

    true_positives = len(expected_marks & predicted_marks)
    false_marks = len((predicted_marks - expected_marks) | (predicted_marks & forbidden_marks))

    recall_part = (true_positives / len(expected_marks)) if expected_marks else 1.0
    penalty = 0.25 * false_marks
    score_5 = round(max(0.0, min(5.0, (recall_part - penalty) * 5.0)), 2)

    return {
        "score_5": score_5,
        "true_positives": true_positives,
        "expected_count": len(expected_marks),
        "false_marks": false_marks,
    }


def score_complex_structure(valid_json: bool, extraction: dict, truth: dict) -> dict:
    """Pillar 3: Scores JSON validity, table fidelity, and overall text coverage."""
    pred_text = extraction.get("extracted_text", "") if valid_json else ""
    exp_text = truth.get("extracted_text", "")
    bow = bag_of_words_score(pred_text, exp_text)

    if not valid_json:
        return {
            "score_5": 0.0,
            "valid_json": False,
            "text_f1": 0.0,
            "table_score": 0.0,
            "bag_of_words": bow,
        }

    text_f1 = token_f1(pred_text, exp_text) if exp_text else 1.0

    pred_tables = extraction.get("tables", [])
    exp_tables = truth.get("tables", [])
    if not exp_tables:
        table_score = 1.0 if not pred_tables else 0.8
    else:
        exp_serialized = json.dumps(exp_tables, sort_keys=True)
        pred_serialized = json.dumps(pred_tables, sort_keys=True)
        table_score = token_f1(pred_serialized, exp_serialized)

    combined = (0.5 * table_score) + (0.5 * text_f1)
    score_5 = round(min(5.0, combined * 5.0), 2)

    return {
        "score_5": score_5,
        "valid_json": True,
        "text_f1": round(text_f1, 3),
        "table_score": round(table_score, 3),
        "bag_of_words": bow,
    }


def normalize_speed_scores(leaderboard: list[dict]) -> None:
    """Normalizes avg_latency_sec across models into a 1.0-5.0 score (fastest=5.0, slowest=1.0)."""
    latencies = [row["avg_latency_sec"] for row in leaderboard if row.get("avg_latency_sec") is not None]
    if not latencies:
        for row in leaderboard:
            row["speed_score_5"] = 0.0
        return

    min_lat = min(latencies)
    max_lat = max(latencies)

    for row in leaderboard:
        lat = row.get("avg_latency_sec")
        if lat is None:
            row["speed_score_5"] = 0.0
        elif max_lat == min_lat:
            row["speed_score_5"] = 5.0
        else:
            ratio = (max_lat - lat) / (max_lat - min_lat)
            row["speed_score_5"] = round(1.0 + (ratio * 4.0), 2)


def grade_all() -> None:
    if not BENCHMARK_DIR.exists():
        raise FileNotFoundError(f"Benchmark directory not found: {BENCHMARK_DIR}")
    if not GROUND_TRUTH_DIR.exists():
        raise FileNotFoundError(f"Ground truth directory not found: {GROUND_TRUTH_DIR}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    per_image_results = []
    model_buckets: dict[str, list[dict]] = {}

    for model_dir in sorted(BENCHMARK_DIR.iterdir()):
        if not model_dir.is_dir():
            continue

        model_slug = model_dir.name
        model_buckets.setdefault(model_slug, [])

        for result_file in sorted(model_dir.glob("*.json")):
            truth_file = GROUND_TRUTH_DIR / result_file.name
            if not truth_file.exists():
                print(f"[SKIP] No ground-truth file for {result_file}")
                continue

            run_data = json.loads(result_file.read_text(encoding="utf-8"))
            truth_data = json.loads(truth_file.read_text(encoding="utf-8"))

            if "error" in run_data:
                graded = {
                    "model_slug": model_slug,
                    "image": result_file.name,
                    "error": run_data["error"],
                    "latency_seconds": None,
                    "pillars": {
                        "handwriting_ink": 0.0,
                        "visual_logic": 0.0,
                        "complex_structure": 0.0,
                    },
                    "bag_of_words": {
                        "bow_f1": 0.0,
                        "bow_cosine": 0.0,
                        "bow_overlap": 0,
                        "pred_tokens": 0,
                        "exp_tokens": 0,
                    },
                    "accuracy_score_15": 0.0,
                }
            else:
                extraction = run_data.get("extraction") or {}
                valid_json = bool(run_data.get("valid_json", False))
                latency_sec = run_data.get("latency_seconds")

                p1 = score_handwriting_and_ink(extraction, truth_data)
                p2 = score_visual_logic(extraction, truth_data)
                p3 = score_complex_structure(valid_json, extraction, truth_data)

                accuracy_15 = round(p1["score_5"] + p2["score_5"] + p3["score_5"], 2)

                graded = {
                    "model_slug": model_slug,
                    "image": run_data.get("image", result_file.name),
                    "latency_seconds": latency_sec,
                    "pillars": {
                        "handwriting_ink": p1["score_5"],
                        "visual_logic": p2["score_5"],
                        "complex_structure": p3["score_5"],
                    },
                    "details": {
                        "handwriting_ink": p1,
                        "visual_logic": p2,
                        "complex_structure": p3,
                    },
                    "bag_of_words": p3["bag_of_words"],
                    "accuracy_score_15": accuracy_15,
                }

            per_image_results.append(graded)
            model_buckets[model_slug].append(graded)

    # Aggregate per-model averages across all graded images
    leaderboard = []
    for model_slug, items in model_buckets.items():
        if not items:
            continue
        count = len(items)
        avg_p1 = round(sum(x["pillars"]["handwriting_ink"] for x in items) / count, 2)
        avg_p2 = round(sum(x["pillars"]["visual_logic"] for x in items) / count, 2)
        avg_p3 = round(sum(x["pillars"]["complex_structure"] for x in items) / count, 2)
        avg_bow_f1 = round(sum(x["bag_of_words"]["bow_f1"] for x in items) / count, 3)
        avg_bow_cos = round(sum(x["bag_of_words"]["bow_cosine"] for x in items) / count, 3)
        avg_acc_15 = round(sum(x["accuracy_score_15"] for x in items) / count, 2)

        valid_latencies = [x["latency_seconds"] for x in items if x.get("latency_seconds") is not None]
        avg_latency = round(sum(valid_latencies) / len(valid_latencies), 2) if valid_latencies else None

        leaderboard.append({
            "model_slug": model_slug,
            "images_graded": count,
            "avg_handwriting_ink_5": avg_p1,
            "avg_visual_logic_5": avg_p2,
            "avg_complex_structure_5": avg_p3,
            "avg_latency_sec": avg_latency,
            "speed_score_5": 0.0,
            "avg_bow_f1": avg_bow_f1,
            "avg_bow_cosine": avg_bow_cos,
            "avg_accuracy_15": avg_acc_15,
            "avg_total_20": avg_acc_15,
        })

    normalize_speed_scores(leaderboard)
    for row in leaderboard:
        row["avg_total_20"] = round(row["avg_accuracy_15"] + row["speed_score_5"], 2)

    for item in per_image_results:
        model_row = next((r for r in leaderboard if r["model_slug"] == item["model_slug"]), None)
        speed_pts = model_row["speed_score_5"] if model_row else 0.0
        item["speed_score_5"] = speed_pts
        item["total_score_20"] = round(item["accuracy_score_15"] + speed_pts, 2)

    leaderboard.sort(key=lambda r: r["avg_total_20"], reverse=True)

    (REPORT_DIR / "per_image_scores.json").write_text(
        json.dumps(per_image_results, indent=2), encoding="utf-8"
    )
    (REPORT_DIR / "model_leaderboard.json").write_text(
        json.dumps(leaderboard, indent=2), encoding="utf-8"
    )

    print("=== MODEL LEADERBOARD (OUT OF 20.0) ===")
    for rank, row in enumerate(leaderboard, start=1):
        lat_text = f"{row['avg_latency_sec']:>5.2f}s" if row["avg_latency_sec"] is not None else "   N/A"
        speed_display = f"{row['speed_score_5']:>4.2f} ({lat_text})"
        print(
            f"{rank}. {row['model_slug']:<15} | Total: {row['avg_total_20']:>5.2f}/20 | "
            f"Ink: {row['avg_handwriting_ink_5']:>4.2f} | "
            f"Logic: {row['avg_visual_logic_5']:>4.2f} | "
            f"Struct: {row['avg_complex_structure_5']:>4.2f} | "
            f"Speed: {speed_display} | "
            # f"BoW-F1: {row['avg_bow_f1']:>5.3f}"
        )


if __name__ == "__main__":
    grade_all()