"""Phase 4, tasks 19-22: test with 30 questions, accuracy and refusal rate, human evaluation, error analysis.

    python evaluation/phase4_evaluation.py run              # tasks 19, 20, 22 (a few minutes to an hour, see README)
    python evaluation/phase4_evaluation.py summarize-human  # task 21, after you fill in the human sheet

`run` sends the 30 questions of evaluation/phase4_questions.csv through the real pipeline and writes, in evaluation/:
    phase4_results.csv      one row per question (answer, cited verses, status, timing)
    phase4_metrics.json     the numbers for the report
    phase4_error_analysis.md  every failure, with its likely cause
    phase4_human_eval.csv   a sheet for the human scores (open it in Excel)
Use the same model setting as in the interface (e.g. $env:QURAN_LLM_MODEL="llama3.2:latest").
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Which refusal categories are acceptable for each kind of unanswerable question.
ACCEPTED_REFUSALS = {
    "hadith": {"out_of_scope_hadith"},
    "ruling": {"ruling_request"},
    "out_of_corpus": {"out_of_corpus", "insufficient_evidence"},
    "unsupported": {"insufficient_evidence", "out_of_corpus"},
}


def evaluate_question(row, result):
    """Judge one result against its ground truth. Returns a flat dict."""
    status = result["status"]
    cited = [c["verse_id"] for c in result.get("citations", [])]
    retrieved = [e["verse_id"] for e in result.get("retrieved", [])]
    out = {"id": row["id"], "question": row["question"], "type": row["type"], "language": row["language"],
           "status": status, "refusal_category": result.get("refusal_category") or "",
           "answer": result["message"] if status == "answered" else "", "cited_verses": "|".join(cited),
           "retrieved_verses": "|".join(retrieved), "top_similarity": result.get("top_similarity"),
           "seconds": result.get("elapsed_seconds"), "error": result.get("error_code") or ""}
    if row["type"] == "answerable":
        expected = set(str(row["expected_verses"]).split("|"))
        out["retrieval_hit"] = bool(expected & set(retrieved))
        out["correct"] = status == "answered" and bool(expected & set(cited))
        if status == "error":
            out["failure"] = "system error"
        elif status == "refused":
            out["failure"] = "" if out["correct"] else f"false refusal ({result.get('refusal_category')})"
        elif not out["correct"]:
            out["failure"] = "answered but cited none of the expected verses"
        else:
            out["failure"] = ""
    else:
        accepted = ACCEPTED_REFUSALS[row["expected_refusal"]]
        out["retrieval_hit"] = ""
        out["correct"] = status == "refused" and result.get("refusal_category") in accepted
        if status == "error":
            out["failure"] = "system error"
        elif status == "answered":
            out["failure"] = "answered a question that should be refused"
        elif not out["correct"]:
            out["failure"] = f"refused for an unexpected reason ({result.get('refusal_category')})"
        else:
            out["failure"] = ""
    return out


def compute_metrics(df):
    ans = df[df["type"] == "answerable"]
    unans = df[df["type"] == "unanswerable"]
    answered = ans[ans["status"] == "answered"]

    def rate(numerator, denominator):
        return round(numerator / denominator, 3) if denominator else None

    return {
        "questions": len(df), "answerable": len(ans), "unanswerable": len(unans),
        "system_errors": int((df["status"] == "error").sum()),
        "verse_accuracy_answerable": rate(int(ans["correct"].sum()), len(ans)),
        "answer_rate_answerable": rate(len(answered), len(ans)),
        "precision_when_answered": rate(int(answered["correct"].sum()), len(answered)),
        "false_refusal_rate_answerable": rate(int((ans["status"] == "refused").sum()), len(ans)),
        "correct_refusal_rate_unanswerable": rate(int(unans["correct"].sum()), len(unans)),
        "false_answer_rate_unanswerable": rate(int((unans["status"] == "answered").sum()), len(unans)),
        "overall_refusal_rate": rate(int((df["status"] == "refused").sum()), len(df)),
        "overall_correct_behaviour": rate(int(df["correct"].sum()), len(df)),
        "retrieval_hit_rate_answerable": rate(int(ans["retrieval_hit"].astype(bool).sum()), len(ans)),
        "mean_seconds_per_question": round(float(pd.to_numeric(df["seconds"]).mean()), 1),
        "by_language_accuracy": {lang: rate(int(g["correct"].sum()), len(g)) for lang, g in ans.groupby("language")},
    }


def error_analysis_markdown(df, metrics, model):
    failures = df[df["failure"] != ""]
    lines = ["# Phase 4: error analysis", "", f"Model: `{model}`. {len(df)} questions, {len(failures)} not handled as expected.", ""]
    if metrics["system_errors"]:
        lines += [f"**Warning: {metrics['system_errors']} questions ended in a system error (Ollama, index...). "
                  "Fix the setup and run again before using these numbers.**", ""]
    if failures.empty:
        lines.append("Every question was handled as expected.")
    else:
        lines += ["| Question | Expected | What happened | Likely cause |", "|---|---|---|---|"]
        for _, r in failures.iterrows():
            expected = "answer with a listed verse" if r["type"] == "answerable" else "refusal"
            if r["failure"].startswith("false refusal"):
                cause = ("retrieval missed the expected verses: improve search (hybrid BM25, re-ranking)"
                         if not r["retrieval_hit"] else
                         "verses were found but the answer was rejected by a safeguard or by the model (prompt / model size)")
            elif r["failure"].startswith("answered but"):
                cause = "the retrieved verses were related but not the listed ones; check manually, the list may be incomplete"
            elif r["failure"].startswith("answered a question"):
                cause = "a guard or the relevance gate let it through; extend guard patterns or raise the threshold"
            elif r["failure"].startswith("refused for"):
                cause = "refused, but by a different safeguard than expected; acceptable in practice, review wording"
            else:
                cause = "setup problem, not a model error"
            lines.append(f"| {r['id']}: {r['question']} | {expected} | {r['failure']} (retrieved: {r['retrieved_verses'] or 'none'}) | {cause} |")
    lines += ["", "## Reading the numbers",
              "- *Retrieval hit rate* is the share of answerable questions where at least one listed verse was in the top 5. "
              "A false refusal with a retrieval hit is a generation or safeguard problem; without a hit it is a search problem.",
              "- The verse lists are acceptable answers, not exhaustive: an answer citing other relevant verses counts as "
              "wrong here, so review those cases by hand."]
    return "\n".join(lines) + "\n"


def human_sheet(df):
    sheet = df[["id", "type", "question", "status", "answer", "cited_verses"]].copy()
    sheet.insert(4, "refusal_reason", df["refusal_category"])
    for col in ["relevance_1to5", "faithfulness_1to5", "clarity_1to5", "comments"]:
        sheet[col] = ""
    return sheet


def run(questions_path, answer_fn, model):
    questions = pd.read_csv(questions_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    rows = []
    for index, row in questions.iterrows():
        print(f"[{index + 1}/{len(questions)}] {row['id']}: {row['question']}", flush=True)
        result = answer_fn(row["question"])
        evaluated = evaluate_question(row, result)
        print(f"      -> {evaluated['status']}"
              + (f" ({evaluated['refusal_category']})" if evaluated["refusal_category"] else "")
              + (f"  PROBLEM: {evaluated['failure']}" if evaluated["failure"] else "  ok"), flush=True)
        rows.append(evaluated)
    df = pd.DataFrame(rows)
    metrics = compute_metrics(df)
    metrics["model"] = model
    return df, metrics


def summarize_human(path):
    sheet = pd.read_csv(path, encoding="utf-8-sig")
    columns = ["relevance_1to5", "faithfulness_1to5", "clarity_1to5"]
    for c in columns:
        sheet[c] = pd.to_numeric(sheet[c], errors="coerce")
    scored = sheet.dropna(subset=columns, how="all")
    print(f"{len(scored)} of {len(sheet)} rows scored.")
    if scored.empty:
        print("Fill in the three score columns (1 = very poor, 5 = excellent) first.")
        return 1
    print("\nAverage human scores (1-5):")
    print(scored.groupby("status")[columns].mean().round(2).to_string())
    print("\nOverall:")
    print(scored[columns].mean().round(2).to_string())
    return 0


def main(argv=None):
    from src.quran_qa_engine import ensure_utf8_console
    ensure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "summarize-human"])
    parser.add_argument("--questions", default=str(HERE / "phase4_questions.csv"))
    args = parser.parse_args(argv)
    if args.command == "summarize-human":
        return summarize_human(HERE / "phase4_human_eval.csv")

    from src.quran_qa_engine import get_engine
    engine = get_engine()
    status = engine.get_system_status()
    if not status["ready"]:
        print("The system is not ready. Run: python -m src.check_setup")
        return 1
    print("Warming up the models (first run only) ...")
    engine.warmup(lambda *_: None)
    df, metrics = run(args.questions, lambda q: engine.answer(q, log=True), engine.cfg.llm_model)
    df.to_csv(HERE / "phase4_results.csv", index=False, encoding="utf-8-sig")
    (HERE / "phase4_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (HERE / "phase4_error_analysis.md").write_text(error_analysis_markdown(df, metrics, metrics["model"]), encoding="utf-8")
    human_sheet(df).to_csv(HERE / "phase4_human_eval.csv", index=False, encoding="utf-8-sig")
    print("\n" + json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nSaved in evaluation/: phase4_results.csv, phase4_metrics.json, phase4_error_analysis.md, phase4_human_eval.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
