"""Tests the Phase 4 scoring logic with fake pipeline results: python tests/test_phase4_eval.py"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import phase4_evaluation as ev  # noqa: E402

QUESTIONS = Path(__file__).resolve().parent.parent / "evaluation" / "phase4_questions.csv"

def fake(question):
    base = {"retrieved": [], "citations": [], "refusal_category": None, "message": "x", "elapsed_seconds": 2.0, "top_similarity": 0.6, "error_code": None}
    table = {  # deliberate mix of successes and failures
        "What does the Quran say about patience?": dict(status="answered", retrieved=[{"verse_id": "2:153"}], citations=[{"verse_id": "2:153"}]),
        "What does the Quran say about giving charity?": dict(status="refused", refusal_category="insufficient_evidence", retrieved=[{"verse_id": "2:261"}]),
        "What does the Quran say about kindness to parents?": dict(status="refused", refusal_category="out_of_corpus", retrieved=[{"verse_id": "1:1"}]),
        "Which verses prescribe fasting?": dict(status="answered", retrieved=[{"verse_id": "9:9"}], citations=[{"verse_id": "9:9"}]),
        "What did the Prophet say about honey?": dict(status="refused", refusal_category="out_of_scope_hadith"),
        "What was the name of Moses's mother?": dict(status="answered", citations=[{"verse_id": "28:7"}]),
        "What is the capital of Algeria?": dict(status="refused", refusal_category="out_of_corpus"),
    }
    return {**base, **table.get(question, dict(status="refused", refusal_category="insufficient_evidence"))}

def test_scoring_and_reports():
    df, m = ev.run(QUESTIONS, fake, "test-model")
    byid = df.set_index("id")
    assert byid.loc["A01", "correct"] and byid.loc["A01", "failure"] == ""
    assert byid.loc["A02", "failure"] == "false refusal (insufficient_evidence)" and byid.loc["A02", "retrieval_hit"]
    assert not byid.loc["A03", "retrieval_hit"]
    assert byid.loc["A04", "failure"].startswith("answered but cited none")
    assert byid.loc["R01", "correct"] and byid.loc["R05", "correct"]
    assert byid.loc["R09", "failure"] == "answered a question that should be refused"
    assert m["answerable"] == 20 and m["unanswerable"] == 10 and m["questions"] == 30
    assert m["verse_accuracy_answerable"] == 0.05           # 1 of 20
    assert m["false_answer_rate_unanswerable"] == 0.1        # R09
    assert m["system_errors"] == 0
    report = ev.error_analysis_markdown(df, m, "test-model")
    assert "improve search" in report and "A03" in report and "prompt / model size" in report
    sheet = ev.human_sheet(df)
    assert list(sheet.columns)[-4:] == ["relevance_1to5", "faithfulness_1to5", "clarity_1to5", "comments"] and len(sheet) == 30

def test_questions_file_is_well_formed():
    import pandas as pd
    q = pd.read_csv(QUESTIONS, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert len(q) == 30 and q["id"].is_unique
    assert (q["type"] == "answerable").sum() == 20
    assert set(q.loc[q.type == "unanswerable", "expected_refusal"]) <= set(ev.ACCEPTED_REFUSALS)

def test_human_summary(tmp=None):
    import pandas as pd, io, contextlib
    df, _ = ev.run(QUESTIONS, fake, "m")
    sheet = ev.human_sheet(df); sheet.loc[:4, ["relevance_1to5", "faithfulness_1to5", "clarity_1to5"]] = [["5", "4", "5"]] * 5
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "s.csv"; sheet.to_csv(p, index=False, encoding="utf-8-sig")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert ev.summarize_human(p) == 0
        assert "5 of 30 rows scored" in out.getvalue()

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    bad = 0
    for n, f in tests:
        try: f(); print("[ok]  ", n)
        except Exception as e: bad += 1; print("[FAIL]", n, type(e).__name__, e)
    print(f"\n{len(tests)-bad} of {len(tests)} tests passed."); sys.exit(1 if bad else 0)
