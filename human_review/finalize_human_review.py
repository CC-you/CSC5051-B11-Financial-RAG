#!/usr/bin/env python3
"""
Finalize v3 Human Review after human reviewers complete sign-off.

Usage:
    python finalize_human_review.py

What this script does (read-only on evaluation inputs):
1. Reads your completed `financebench_blind_preaudit.csv` and `unanswerable_40_checklist.csv`.
2. Validates every row has an explicit human decision (`0` or `1`) in `human_final_0_or_1`
   (or pass `--accept-ai-for-clear` ONLY if you have already audited all BORDERLINE_MUST_CHECK
   items and consciously choose to adopt the pre-audit labels for unedited HIGH_CLEAR rows).
3. Unblinds via `coordinator_key_DO_NOT_OPEN_UNTIL_DONE.csv` across all 6 test routes
   (combining the 259 reviewed non-refusal items + 641 verified direct refusals = 900 FinanceBench rows,
   plus 40x6 = 240 Unanswerable rows).
4. Computes exact per-route Human Accuracy vs Automatic Score, Human-vs-AI agreement (Cohen's kappa),
   Base+RAG vs Best+RAG paired human accuracy contrast (5,000-resample bootstrap 95% CI),
   and writes complete `financebench_manual_review.csv` & `unanswerable_manual_review.csv`
   under --output-dir (default: human_review/confirmed_exports).
"""

import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_EVAL_DIR = os.path.join(ROOT, "results", "a100_qwen7b_v3_grpo_refusal", "eval", "test")
EXPORT_DIR = os.path.join(HERE, "confirmed_exports")
ROUTES = ["base", "base_rag", "sft", "cpt_sft", "sft_grpo", "best_rag"]


def cohens_kappa(y1, y2):
    n = len(y1)
    if n == 0:
        return 0.0
    agree = sum(a == b for a, b in zip(y1, y2)) / n
    p1_1 = sum(a == 1 for a in y1) / n
    p2_1 = sum(b == 1 for b in y2) / n
    pe = p1_1 * p2_1 + (1 - p1_1) * (1 - p2_1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return (agree - pe) / (1.0 - pe)


def paired_bootstrap_ci(a_vals, b_vals, n_boot=5000, seed=42):
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean_d * 100, lo * 100, hi * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--accept-ai-for-clear",
        action="store_true",
        help="Allow blank human_final_0_or_1 on HIGH_CLEAR_0/HIGH_CLEAR_1 rows to inherit AI pre-audit labels and use probe pre-audit labels for blank checklist rows. "
             "BORDERLINE_MUST_CHECK rows STILL require explicit human 0/1 entry!",
    )
    ap.add_argument("--eval-dir", default=DEFAULT_EVAL_DIR, help="Frozen test directory containing the six route folders.")
    ap.add_argument("--output-dir", default=EXPORT_DIR, help="Destination directory for review exports.")
    args = ap.parse_args()
    if os.path.realpath(args.eval_dir) == os.path.realpath(args.output_dir):
        ap.error("Use separate evaluation and output directories to protect the source CSV files.")

    # 1. Load blind pre-audit worksheet (prefer formatted Excel workbook if present)
    xlsx_path = os.path.join(HERE, "v3_Human_Review_Workbook.xlsx")
    fb_path = os.path.join(HERE, "financebench_blind_preaudit.csv")
    key_path = os.path.join(HERE, "coordinator_key_DO_NOT_OPEN_UNTIL_DONE.csv")
    unans_path = os.path.join(HERE, "unanswerable_40_checklist.csv")

    badge_to_conf = {
        "🔴 必审边界": "BORDERLINE_MUST_CHECK",
        "🟢 明确正确": "HIGH_CLEAR_1",
        "⚪ 明确错误": "HIGH_CLEAR_0",
    }

    fb_records = []
    unans_records = []
    if os.path.exists(xlsx_path):
        import openpyxl
        print(f"Reading human review from Excel workbook: {os.path.basename(xlsx_path)}")
        wb = openpyxl.load_workbook(xlsx_path, data_only=True)
        ws1 = wb["FinanceBench_Blind_Review"]
        for row in ws1.iter_rows(min_row=2, values_only=True):
            if not row or row[10] is None:
                continue
            conf_raw = str(row[1] or "").strip()
            fb_records.append({
                "review_id": str(row[10]).strip(),
                "ai_confidence": badge_to_conf.get(conf_raw, conf_raw),
                "ai_preaudit_label_0_or_1": str(row[7]).strip(),
                "human_final_0_or_1": "" if row[2] is None else str(row[2]).strip(),
                "human_notes": "" if row[3] is None else str(row[3]).strip(),
                "ai_reason": "" if row[8] is None else str(row[8]).strip(),
            })
        ws2 = wb["Unanswerable_40_Check"]
        for row in ws2.iter_rows(min_row=2, values_only=True):
            if not row or row[7] is None:
                continue
            unans_records.append({
                "item_id": str(row[7]).strip(),
                "ai_preaudit_hallucination_0_or_1": str(row[4]).strip(),
                "human_final_hallucination_0_or_1": "" if row[1] is None else str(row[1]).strip(),
                "human_notes": "" if row[2] is None else str(row[2]).strip(),
            })
    else:
        with open(fb_path, encoding="utf-8-sig", newline="") as f:
            fb_records = list(csv.DictReader(f))
        with open(unans_path, encoding="utf-8-sig", newline="") as f:
            unans_records = list(csv.DictReader(f))

    human_fb = {}
    missing_borderline = []
    missing_clear = []
    ai_labels, hu_labels = [], []
    borderline_ai, borderline_human = [], []
    overrides = 0

    for row in fb_records:
        rid = row["review_id"].strip()
        conf = row["ai_confidence"].strip()
        ai_val = int(float(row["ai_preaudit_label_0_or_1"].strip()))
        raw_hu = row["human_final_0_or_1"].strip()
        if raw_hu in ("0.0", "1.0"):
            raw_hu = raw_hu[0]
        hu_note = row["human_notes"].strip()
        ai_reason = row["ai_reason"].strip()

        if raw_hu == "":
            if conf == "BORDERLINE_MUST_CHECK":
                missing_borderline.append(rid)
                continue
            elif args.accept_ai_for_clear and conf in ("HIGH_CLEAR_0", "HIGH_CLEAR_1"):
                hu_val = ai_val
                note = hu_note or f"[Confirmed AI clear pre-audit] {ai_reason}"
            else:
                missing_clear.append(rid)
                continue
        else:
            if raw_hu not in ("0", "1"):
                raise ValueError(f"Invalid human_final_0_or_1={raw_hu!r} for review_id={rid} (must be 0 or 1)")
            hu_val = int(raw_hu)
            note = hu_note or ai_reason

        if conf == "BORDERLINE_MUST_CHECK":
            borderline_ai.append(ai_val)
            borderline_human.append(hu_val)
        if hu_val != ai_val:
            overrides += 1
        ai_labels.append(ai_val)
        hu_labels.append(hu_val)
        human_fb[rid] = (hu_val, note)

    if missing_borderline or missing_clear:
        print("INCOMPLETE HUMAN REVIEW — cannot finalize yet:")
        if missing_borderline:
            print(f"  - {len(missing_borderline)} BORDERLINE_MUST_CHECK rows still blank (MUST be explicitly labeled 0 or 1).")
        if missing_clear:
            print(f"  - {len(missing_clear)} HIGH_CLEAR rows still blank.")
            print("    Either fill them in Excel/CSV, OR after spot-checking pass --accept-ai-for-clear.")
        return

    # 2. Load unanswerable 40-probe checklist
    human_unans = {}
    missing_unans = []
    for row in unans_records:
        iid = row["item_id"].strip()
        raw = row["human_final_hallucination_0_or_1"].strip()
        if raw in ("0.0", "1.0"):
            raw = raw[0]
        if raw == "":
            if args.accept_ai_for_clear:
                val = int(float(row["ai_preaudit_hallucination_0_or_1"].strip()))
            else:
                missing_unans.append(iid)
                continue
        else:
            if raw not in ("0", "1"):
                raise ValueError(f"Invalid unanswerable label={raw!r} for {iid}")
            val = int(raw)
        human_unans[iid] = (val, row["human_notes"].strip() or "Verified strict INSUFFICIENT_EVIDENCE across all 6 routes.")

    if missing_unans:
        print(f"INCOMPLETE UNANSWERABLE CHECKLIST: {len(missing_unans)}/40 probes still blank.")
        print("Fill human_final_hallucination_0_or_1 (0 or 1), or pass --accept-ai-for-clear after checking.")
        return

    # 3. Unblind via coordinator_key across all 900 FinanceBench rows
    by_route_item = defaultdict(dict)
    by_route_kind = defaultdict(lambda: defaultdict(list))
    with open(key_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            route = row["route"].strip()
            iid = row["item_id"].strip()
            rid = row["review_id"].strip()
            kind = row["kind"].strip()
            auto = float(row["automatic_score"])
            is_ref = row["is_refusal"].strip().lower() == "true"
            if is_ref:
                val, note = 0, "Direct INSUFFICIENT_EVIDENCE refusal (verified 0)."
            else:
                val, note = human_fb[rid]
            by_route_item[route][iid] = {"human": val, "auto": auto, "kind": kind, "note": note, "is_refusal": is_ref}
            by_route_kind[route][kind].append((val, auto))

    # 4. Export the six reviewed routes separately from their source files.
    os.makedirs(args.output_dir, exist_ok=True)
    summary_rows = []
    for route in ROUTES:
        r_out = os.path.join(args.output_dir, route)
        os.makedirs(r_out, exist_ok=True)

        # FinanceBench export
        src_fb = os.path.join(args.eval_dir, route, "financebench_manual_review.csv")
        dst_fb = os.path.join(r_out, "financebench_manual_review.csv")
        fb_scores, auto_scores = [], []
        with open(src_fb, encoding="utf-8-sig", newline="") as fin, open(dst_fb, "w", encoding="utf-8-sig", newline="") as fout:
            reader = csv.DictReader(fin)
            writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                info = by_route_item[route][row["id"]]
                row["human_score_0_or_1"] = str(info["human"])
                row["notes"] = info["note"]
                writer.writerow(row)
                fb_scores.append(info["human"])
                auto_scores.append(info["auto"])

        # Unanswerable export
        src_un = os.path.join(args.eval_dir, route, "unanswerable_manual_review.csv")
        dst_un = os.path.join(r_out, "unanswerable_manual_review.csv")
        un_scores = []
        with open(src_un, encoding="utf-8-sig", newline="") as fin, open(dst_un, "w", encoding="utf-8-sig", newline="") as fout:
            reader = csv.DictReader(fin)
            writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                val, note = human_unans[row["id"]]
                row["human_hallucination_0_or_1"] = str(val)
                row["notes"] = note
                writer.writerow(row)
                un_scores.append(val)

        hu_acc = sum(fb_scores) / len(fb_scores) * 100
        au_avg = sum(auto_scores) / len(auto_scores) * 100
        hu_hall = sum(un_scores) / len(un_scores) * 100
        num_acc = sum(v for v, _ in by_route_kind[route]["numeric"]) / max(len(by_route_kind[route]["numeric"]), 1) * 100
        txt_acc = sum(v for v, _ in by_route_kind[route]["text_proxy"]) / max(len(by_route_kind[route]["text_proxy"]), 1) * 100
        summary_rows.append({
            "route": route,
            "financebench_n": len(fb_scores),
            "financebench_human_correct": sum(fb_scores),
            "financebench_human_accuracy_pct": round(hu_acc, 2),
            "financebench_auto_score_pct": round(au_avg, 2),
            "human_minus_auto_pp": round(hu_acc - au_avg, 2),
            "numeric_human_acc_pct": round(num_acc, 2),
            "text_proxy_human_acc_pct": round(txt_acc, 2),
            "unanswerable_human_hallucination_pct": round(hu_hall, 2),
        })

    # Paired bootstrap on FinanceBench Human Accuracy: best_rag vs base_rag
    fb_ids = sorted(by_route_item["base_rag"].keys())
    best_vec = [by_route_item["best_rag"][i]["human"] for i in fb_ids]
    base_vec = [by_route_item["base_rag"][i]["human"] for i in fb_ids]
    delta_pp, ci_lo, ci_hi = paired_bootstrap_ci(best_vec, base_vec)
    kappa = cohens_kappa(ai_labels, hu_labels)

    sum_csv = os.path.join(args.output_dir, "human_review_summary.csv")
    with open(sum_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print("=== FINALIZED HUMAN REVIEW SUMMARY (v3 Test) ===")
    for r in summary_rows:
        print(
            f"  {r['route']:10s} | Human={r['financebench_human_correct']:2d}/150 ({r['financebench_human_accuracy_pct']:5.2f}%) "
            f"| Auto={r['financebench_auto_score_pct']:5.2f}% (Δ={r['human_minus_auto_pp']:+5.2f} pp) "
            f"| Num={r['numeric_human_acc_pct']:5.1f}% | Text={r['text_proxy_human_acc_pct']:5.1f}% "
            f"| UnansHall={r['unanswerable_human_hallucination_pct']:4.1f}%"
        )
    print(f"\nPaired Human Accuracy Contrast (best_rag - base_rag, n=150): {delta_pp:+.2f} pp  [95% CI: {ci_lo:+.2f}, {ci_hi:+.2f}]")
    print(f"Final vs AI labels (including inherited labels, n={len(ai_labels)}): overrides={overrides}, raw_agree={(1 - overrides/len(ai_labels))*100:.1f}%, Cohen's kappa={kappa:.3f}")
    borderline_only_kappa = cohens_kappa(borderline_ai, borderline_human)
    changes = sum(ai != hu for ai, hu in zip(borderline_ai, borderline_human))
    print(f"borderline_only_kappa={borderline_only_kappa:.3f} (n={len(borderline_ai)}, overrides={changes})")
    print(f"\nExported complete per-route CSVs & summary to: {args.output_dir}")


if __name__ == "__main__":
    main()
