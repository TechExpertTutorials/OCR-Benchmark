import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "grading_reports"
BENCHMARK_DIR = BASE_DIR / "benchmark_outputs"
GROUND_TRUTH_DIR = BASE_DIR / "ground_truth"
OVERLAY_DIR = REPORT_DIR / "scorecards"


def status_icon(score_5: float, hallucinations: int = 0, false_marks: int = 0) -> str:
    if hallucinations > 0 or false_marks > 0 or score_5 < 2.50:
        return "❌"
    if score_5 < 4.00:
        return "⚠️"
    return "✅"


def bow_icon(bow_f1: float) -> str:
    if bow_f1 >= 0.80:
        return "✅"
    if bow_f1 >= 0.50:
        return "⚠️"
    return "❌"


def tier_label(total_20: float, any_error: bool) -> str:
    if any_error or total_20 < 10.00:
        return "🔴 Fail/Avoid"
    if total_20 < 15.00:
        return "🟡 Acceptable"
    return "🟢 Best-in-Class"


def build_highlights(model_slug: str, per_image_items: list[dict]) -> tuple[list[str], list[str]]:
    """Extracts concrete green/red output highlights from per_image_scores, benchmark_outputs, and ground_truth."""
    greens: list[str] = []
    reds: list[str] = []

    for item in per_image_items:
        img_name = item.get("image", "unknown.json")
        if "error" in item:
            reds.append(f"{img_name}: run error ({item['error']})")
            continue

        details = item.get("details") or {}
        ink = details.get("handwriting_ink") or {}
        vis = details.get("visual_logic") or {}
        struct = details.get("complex_structure") or {}
        bow = item.get("bag_of_words") or {}

        if ink.get("hallucinations", 0) > 0:
            reds.append(f"{img_name}: {ink['hallucinations']} hallucinated blank/null key(s)")
        elif ink.get("total_fields", 0) > 0 and ink.get("score_5", 0) >= 4.0:
            greens.append(f"{img_name}: {ink['matched_fields']}/{ink['total_fields']} key fields matched")

        if vis.get("false_marks", 0) > 0:
            reds.append(f"{img_name}: {vis['false_marks']} false mark(s)")
        elif vis.get("expected_count", 0) > 0 and vis.get("true_positives", 0) == vis.get("expected_count", 0):
            greens.append(f"{img_name}: all {vis['expected_count']} mark(s) detected")

        if struct.get("valid_json") is False:
            reds.append(f"{img_name}: invalid JSON output")
        else:
            if struct.get("table_score", 0) < 0.70:
                reds.append(f"{img_name}: low table score ({struct.get('table_score', 0):.3f})")
            elif struct.get("table_score", 0) >= 0.85:
                greens.append(f"{img_name}: strong table score ({struct.get('table_score', 0):.3f})")

        if bow.get("bow_f1", 0) < 0.60:
            reds.append(f"{img_name}: low BoW-F1 ({bow.get('bow_f1', 0):.3f})")

        # Inspect raw predicted table keys vs ground truth table keys when available
        pred_file = BENCHMARK_DIR / model_slug / img_name
        truth_file = GROUND_TRUTH_DIR / img_name
        if pred_file.exists() and truth_file.exists():
            try:
                pred_json = json.loads(pred_file.read_text(encoding="utf-8"))
                truth_json = json.loads(truth_file.read_text(encoding="utf-8"))
                pred_ext = pred_json.get("extraction") or {}
                pred_tables = pred_ext.get("tables") or []
                truth_tables = truth_json.get("tables") or []
                if pred_tables and truth_tables and isinstance(pred_tables[0], list) and isinstance(truth_tables[0], list):
                    if pred_tables[0] and truth_tables[0] and isinstance(pred_tables[0][0], dict) and isinstance(truth_tables[0][0], dict):
                        p_keys = set(pred_tables[0][0].keys())
                        t_keys = set(truth_tables[0][0].keys())
                        if p_keys != t_keys:
                            reds.append(f"{img_name}: table keys {sorted(p_keys)} vs truth {sorted(t_keys)}")
            except Exception:
                pass

    return greens[:3], reds[:3]


def format_model_scorecard(row: dict, per_image_items: list[dict]) -> str:
    slug = row["model_slug"]
    total_20 = row.get("avg_total_20", 0.0)
    acc_15 = row.get("avg_accuracy_15", 0.0)
    p1 = row.get("avg_handwriting_ink_5", 0.0)
    p2 = row.get("avg_visual_logic_5", 0.0)
    p3 = row.get("avg_complex_structure_5", 0.0)
    speed_5 = row.get("speed_score_5", 0.0)
    lat = row.get("avg_latency_sec")
    bow_f1 = row.get("avg_bow_f1", 0.0)
    bow_cos = row.get("avg_bow_cosine", 0.0)

    any_error = any("error" in x for x in per_image_items)
    tier = tier_label(total_20, any_error)

    tot_hallucinations = sum((x.get("details") or {}).get("handwriting_ink", {}).get("hallucinations", 0) for x in per_image_items)
    tot_false_marks = sum((x.get("details") or {}).get("visual_logic", {}).get("false_marks", 0) for x in per_image_items)
    tot_matched = sum((x.get("details") or {}).get("handwriting_ink", {}).get("matched_fields", 0.0) for x in per_image_items)
    tot_fields = sum((x.get("details") or {}).get("handwriting_ink", {}).get("total_fields", 0) for x in per_image_items)
    tot_tp = sum((x.get("details") or {}).get("visual_logic", {}).get("true_positives", 0) for x in per_image_items)
    tot_exp_marks = sum((x.get("details") or {}).get("visual_logic", {}).get("expected_count", 0) for x in per_image_items)
    avg_tbl = round(
        sum((x.get("details") or {}).get("complex_structure", {}).get("table_score", 0.0) for x in per_image_items)
        / max(1, len(per_image_items)),
        3,
    )
    avg_txt_f1 = round(
        sum((x.get("details") or {}).get("complex_structure", {}).get("text_f1", 0.0) for x in per_image_items)
        / max(1, len(per_image_items)),
        3,
    )

    i1 = status_icon(p1, hallucinations=tot_hallucinations)
    i2 = status_icon(p2, false_marks=tot_false_marks)
    i3 = status_icon(p3)
    i_bow = bow_icon(bow_f1)
    i_spd = status_icon(speed_5)

    lat_str = f"{lat:.2f}s" if lat is not None else "N/A"
    greens, reds = build_highlights(slug, per_image_items)
    green_line = "; ".join(greens) if greens else "None flagged"
    red_line = "; ".join(reds) if reds else "None flagged"

    return (
        f"============================================================\n"
        f"MODEL: {slug:<22} TIER: {tier}\n"
        f"TOTAL SCORE: {total_20:>5.2f} / 20.00        AVG LATENCY: {lat_str}\n"
        f"============================================================\n"
        f"ACCURACY PILLARS (0.00 - 5.00 each | Subtotal: {acc_15:>5.2f} / 15.00)\n"
        f"  {i1} Handwriting & Ink (Pillar 1):   {p1:>4.2f} / 5.00   (Matched: {tot_matched:.1f}/{tot_fields}, Hallucinations: {tot_hallucinations})\n"
        f"  {i2} Visual Logic & Marks (Pillar 2): {p2:>4.2f} / 5.00   (TP: {tot_tp}/{tot_exp_marks}, False Marks: {tot_false_marks})\n"
        f"  {i3} Complex Structure (Pillar 3):  {p3:>4.2f} / 5.00   (Table: {avg_tbl:.3f}, Text F1: {avg_txt_f1:.3f})\n"
        f"\n"
        f"EXTRACTED_TEXT BAG-OF-WORDS\n"
        f"  {i_bow} BoW-F1: {bow_f1:.4f}   |   BoW-Cosine: {bow_cos:.4f}\n"
        f"\n"
        f"NORMALIZED SPEED (1.00 - 5.00 across run)\n"
        f"  {i_spd} Speed Score:                  {speed_5:>4.2f} / 5.00   (Avg: {lat_str})\n"
        f"\n"
        f"OUTPUT HIGHLIGHTS\n"
        f"  🟢 Pass / Match: {green_line}\n"
        f"  🔴 Drift / Trap: {red_line}\n"
        f"============================================================\n"
    )


def format_master_matrix_markdown(leaderboard: list[dict], per_image_by_model: dict[str, list[dict]]) -> str:
    lines = [
        "# Master Comparison Matrix (20.0-Point Benchmark)",
        "",
        "| Tier | Model | Total (/20) | Ink (/5) | Logic (/5) | Struct (/5) | BoW-F1 / Cos | Speed (/5 & Latency) | Highlights |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for row in leaderboard:
        slug = row["model_slug"]
        items = per_image_by_model.get(slug, [])
        any_error = any("error" in x for x in items)
        tier = tier_label(row.get("avg_total_20", 0.0), any_error)

        p1 = row.get("avg_handwriting_ink_5", 0.0)
        p2 = row.get("avg_visual_logic_5", 0.0)
        p3 = row.get("avg_complex_structure_5", 0.0)
        spd = row.get("speed_score_5", 0.0)
        lat = row.get("avg_latency_sec")
        lat_str = f"{lat:.2f}s" if lat is not None else "N/A"
        bow_f1 = row.get("avg_bow_f1", 0.0)
        bow_cos = row.get("avg_bow_cosine", 0.0)
        tot = row.get("avg_total_20", 0.0)

        greens, reds = build_highlights(slug, items)
        summary_bits = []
        if greens:
            summary_bits.append(f"🟢 {greens[0]}")
        if reds:
            summary_bits.append(f"🔴 {reds[0]}")
        highlights_col = " · ".join(summary_bits) if summary_bits else "—"

        lines.append(
            f"| {tier} | `{slug}` | **{tot:.2f}** | {p1:.2f} {status_icon(p1)} | {p2:.2f} {status_icon(p2)} | "
            f"{p3:.2f} {status_icon(p3)} | {bow_f1:.3f} / {bow_cos:.3f} {bow_icon(bow_f1)} | "
            f"{spd:.2f} ({lat_str}) {status_icon(spd)} | {highlights_col} |"
        )

    return "\n".join(lines) + "\n"


def generate_templates() -> None:
    leaderboard_path = REPORT_DIR / "model_leaderboard.json"
    per_image_path = REPORT_DIR / "per_image_scores.json"

    if not leaderboard_path.exists() or not per_image_path.exists():
        raise FileNotFoundError(
            f"Missing grading reports in {REPORT_DIR}. Run CompareOutput.py first."
        )

    leaderboard = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    per_image_results = json.loads(per_image_path.read_text(encoding="utf-8"))

    per_image_by_model: dict[str, list[dict]] = {}
    for item in per_image_results:
        per_image_by_model.setdefault(item["model_slug"], []).append(item)

    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    all_cards_text: list[str] = []

    for row in leaderboard:
        slug = row["model_slug"]
        card = format_model_scorecard(row, per_image_by_model.get(slug, []))
        (OVERLAY_DIR / f"{slug}_scorecard.txt").write_text(card, encoding="utf-8")
        all_cards_text.append(card)

    (OVERLAY_DIR / "all_model_scorecards.txt").write_text("\n".join(all_cards_text), encoding="utf-8")

    master_md = format_master_matrix_markdown(leaderboard, per_image_by_model)
    (REPORT_DIR / "master_comparison_matrix.md").write_text(master_md, encoding="utf-8")

    print(f"Generated {len(leaderboard)} individual scorecards in: {OVERLAY_DIR}")
    print(f"Generated master comparison matrix at: {REPORT_DIR / 'master_comparison_matrix.md'}")
    print("\n" + master_md)


if __name__ == "__main__":
    generate_templates()
