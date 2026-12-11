"""Offline tests for the engine: no GPU, no Ollama, no model downloads.

Run from the project folder:   python tests/test_engine_offline.py
(or `pytest tests` if you have pytest).  Needs only pandas, numpy and requests.

The REAL dataset and the REAL safeguard code are used.  Only three things are replaced by
fakes: the retriever, the language model and the HTTP layer.  So these tests prove the
program logic (guards, refusals, citation checks, error handling), not the quality of
BGE-M3 or Llama 3: that was measured in the live Colab runs (Phase 3 report, Run 2).
"""
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import quran_qa_engine as engine_module  # noqa: E402
from src.quran_qa_engine import (OllamaError, OllamaTimeout, QuranQAEngine, SetupError, load_config)  # noqa: E402
from src.quran_safeguards import build_evidence_from_ids, classify_question_scope, validate_llm_output  # noqa: E402

THRESHOLD = 0.521
PATIENCE_IDS = ["42:43", "90:17", "16:127", "16:42", "29:59"]


def make_engine(tmp):
    cfg = load_config()
    cfg.log_path = Path(tmp) / "answers_log.jsonl"
    engine = QuranQAEngine(cfg)
    engine.load_dataset()
    engine._ensure_llm_ready = lambda: None
    return engine


def fake_retrieval(engine, ids, top_similarity):
    similarities = {verse_id: round(top_similarity - 0.01 * i, 4) for i, verse_id in enumerate(ids)}
    evidence = build_evidence_from_ids(ids, engine.verse_lookup, similarities)
    engine.retrieve = lambda question, top_k=None: evidence
    return evidence


def fake_llm(engine, answer_payload, grounding_payload=None):
    """Replace the chat call: first call returns the answer, second call the grounding verdict."""
    calls = []

    def chat(messages, response_format=None, options=None):
        calls.append(response_format)
        is_grounding = response_format is not None and "supported" in response_format.get("properties", {})
        payload = grounding_payload if is_grounding else answer_payload
        return payload if isinstance(payload, str) else json.dumps(payload)

    engine._chat = chat
    return calls


GOOD_ANSWER = {"status": "answered",
               "answer": "Patience is described as a matter requiring determination (42:43) and as part of faith (90:17).",
               "cited_verse_ids": ["42:43", "90:17"]}
GOOD_GROUNDING = {"supported": True, "unsupported_statements": []}


# ---- dataset --------------------------------------------------------------- #
def test_dataset_loads_and_is_verified():
    with tempfile.TemporaryDirectory() as tmp:
        lookup = make_engine(tmp).verse_lookup
    assert len(lookup) == 6236
    assert lookup["2:1"]["ar_display"] == "الٓمٓ", "the Basmala must be removed from the display text of 2:1"
    assert lookup["2:153"]["en_sahih"].startswith("O you who have believed")


def test_missing_dataset_gives_a_clear_setup_error():
    cfg = load_config()
    cfg.dataset_path = Path("/nonexistent/verses.csv")
    try:
        QuranQAEngine(cfg).load_dataset()
    except SetupError as error:
        assert error.code == "dataset_missing" and error.fix
    else:
        raise AssertionError("expected SetupError")


# ---- guards (notebook 06, cell 29) ------------------------------------------ #
def test_scope_guards():
    expected = {
        "What does the Quran say about patience?": None,
        "What did the prophet Musa say to Pharaoh?": None,
        "Which verses mention al-Masjid al-Haram?": None,
        "ما هي الآيات التي تذكر المسجد الحرام؟": None,
        "What did the Prophet say about honey?": "out_of_scope_hadith",
        "ماذا قال النبي عن عسل النحل؟": "out_of_scope_hadith",
        "ما هي أحاديث الصبر على المرض؟": "out_of_scope_hadith",
        "Is it permissible to trade cryptocurrency?": "ruling_request",
        "هل الموسيقى حرام؟": "ruling_request",
        "ما حكم صلاة الجماعة؟": "ruling_request",
        "": "invalid_input",
        "x" * 501: "invalid_input",
    }
    for question, category in expected.items():
        assert classify_question_scope(question)[0] == category, question[:40]


# ---- citation validation: 11 adversarial outputs (notebook 06, cell 46) ------ #
def test_citation_validation_adversarial():
    from src.quran_safeguards import build_evidence_from_ids as build
    with tempfile.TemporaryDirectory() as tmp:
        lookup = make_engine(tmp).verse_lookup
    evidence = build(["2:153", "2:155", "2:156", "3:200", "39:10"], lookup)
    altered = "يا ايها الذين امنوا استعينوا بالصبر والصيام ان الله مع الصابرين"
    cases = [
        (True, {"status": "answered", "answer": "Believers are told to seek help through patience and prayer (2:153).", "cited_verse_ids": ["2:153"]}),
        (True, {"status": "answered", "answer": "يُبشَّر الصابرون (٢:١٥٥).", "cited_verse_ids": []}),
        (True, {"status": "answered", "answer": f"The verse says «{lookup['2:153']['ar_display']}» (2:153).", "cited_verse_ids": ["2:153"]}),
        (False, {"status": "answered", "answer": "Patience is praised (2:999).", "cited_verse_ids": ["2:999"]}),
        (False, {"status": "answered", "answer": "Patience is praised (2:153, 1:1).", "cited_verse_ids": ["2:153", "1:1"]}),
        (False, {"status": "answered", "answer": "See (3:999).", "cited_verse_ids": ["3:200"]}),
        (False, {"status": "answered", "answer": "Patience is praised.", "cited_verse_ids": ["Al-Baqarah verse"]}),
        (False, {"status": "answered", "answer": f"The verse says «{altered}» (2:153).", "cited_verse_ids": ["2:153"]}),
        (False, {"status": "answered", "answer": "The patient receive 70 rewards (39:10).", "cited_verse_ids": ["39:10"]}),
        (False, {"status": "answered", "answer": "Patience is a virtue.", "cited_verse_ids": []}),
        (False, {"status": "answered", "answer": "See 2:153-155.", "cited_verse_ids": ["2:153"]}),
    ]
    for index, (should_accept, output) in enumerate(cases):
        valid = validate_llm_output(output, evidence, lookup, question="What does the Quran say about patience?")["is_valid"]
        assert valid == should_accept, f"case {index}: expected {'accept' if should_accept else 'reject'}"


# ---- pipeline ---------------------------------------------------------------- #
def test_answered_with_verified_citations():
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(tmp)
        fake_retrieval(engine, PATIENCE_IDS, 0.59)
        calls = fake_llm(engine, GOOD_ANSWER, GOOD_GROUNDING)
        stages = []
        result = engine.answer("What does the Quran say about patience?", on_stage=lambda f, t: stages.append((f, t)))
        assert result["status"] == "answered", result
        assert [c["verse_id"] for c in result["citations"]] == ["42:43", "90:17"]
        assert result["citations"][0]["arabic_text"] == engine.verse_lookup["42:43"]["ar_display"]
        assert len(calls) == 2, "answer call + grounding call"
        assert [f for f, _ in stages] == sorted(f for f, _ in stages), "progress must only move forward"
        logged = [json.loads(line) for line in (Path(tmp) / "answers_log.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(logged) == 1 and logged[0]["status"] == "answered"


def test_hadith_and_ruling_are_refused_before_any_model_is_used():
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(tmp)
        engine.retrieve = lambda *a, **k: (_ for _ in ()).throw(AssertionError("retrieval must not run"))
        engine._chat = lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM must not run"))
        for question, category in [("What did the Prophet say about honey?", "out_of_scope_hadith"),
                                   ("ما حكم صلاة الجماعة؟", "ruling_request")]:
            result = engine.answer(question)
            assert result["status"] == "refused" and result["refusal_category"] == category
        arabic = engine.answer("ما حكم صلاة الجماعة؟")
        assert "عذرًا" in arabic["message"], "refusal must be in the language of the question"


def test_low_similarity_is_refused_as_out_of_corpus_without_calling_the_llm():
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(tmp)
        fake_retrieval(engine, ["41:33", "32:7", "95:4"], 0.507)
        engine._chat = lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM must not run"))
        result = engine.answer("What is the best programming language?")
        assert result["status"] == "refused" and result["refusal_category"] == "out_of_corpus"


def test_model_abstention_malformed_output_and_bad_citations_are_all_refused():
    scenarios = {
        "model says not found": {"status": "not_found", "answer": "Not found in the provided text.", "cited_verse_ids": []},
        "malformed JSON": "this is not json",
        "unretrieved verse cited": {"status": "answered", "answer": "Patience is praised (2:153).", "cited_verse_ids": ["2:153"]},
        "invented number": {"status": "answered", "answer": "There are 70 rewards (42:43).", "cited_verse_ids": ["42:43"]},
        "no citation": {"status": "answered", "answer": "Patience is good.", "cited_verse_ids": []},
    }
    for name, payload in scenarios.items():
        with tempfile.TemporaryDirectory() as tmp:
            engine = make_engine(tmp)
            fake_retrieval(engine, PATIENCE_IDS, 0.59)
            fake_llm(engine, payload, GOOD_GROUNDING)
            result = engine.answer("What does the Quran say about patience?")
            assert result["status"] == "refused" and result["refusal_category"] == "insufficient_evidence", name
            assert result["citations"] == [], name


def test_grounding_check_failure_refuses_the_answer():
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(tmp)
        fake_retrieval(engine, PATIENCE_IDS, 0.59)
        fake_llm(engine, GOOD_ANSWER, {"supported": False, "unsupported_statements": ["claim X"]})
        result = engine.answer("What does the Quran say about patience?")
        assert result["status"] == "refused" and "claim X" in result["refusal_reason"]


def test_grounding_check_can_be_switched_off():
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(tmp)
        fake_retrieval(engine, PATIENCE_IDS, 0.59)
        calls = fake_llm(engine, GOOD_ANSWER)
        result = engine.answer("What does the Quran say about patience?", enable_grounding_check=False)
        assert result["status"] == "answered" and len(calls) == 1


# ---- errors never crash and always carry a fix -------------------------------- #
def test_setup_problems_become_error_results_with_fix_steps():
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(tmp)

        def missing_index(*a, **k):
            raise SetupError("index_missing", "No verse index was found.", ["Build the index once with: `python -m src.build_index`"])

        engine.retrieve = missing_index
        result = engine.answer("What does the Quran say about patience?")
        assert result["status"] == "error" and result["error_code"] == "index_missing" and result["fix"]


def test_ollama_down_is_reported_before_retrieval():
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(tmp)

        def not_running():
            raise SetupError("ollama_not_running", "Ollama is not answering.", ["Start Ollama."])

        engine._ensure_llm_ready = not_running
        engine.retrieve = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must fail fast, before retrieval"))
        result = engine.answer("What does the Quran say about patience?")
        assert result["status"] == "error" and result["error_code"] == "ollama_not_running"


def test_timeout_and_unexpected_exceptions_do_not_escape():
    for exception, code in [(OllamaTimeout("slow"), "llm_timeout"), (OllamaError("boom"), "llm_error"),
                            (ValueError("bug"), "unexpected")]:
        with tempfile.TemporaryDirectory() as tmp:
            engine = make_engine(tmp)
            fake_retrieval(engine, PATIENCE_IDS, 0.59)

            def failing_chat(*a, _e=exception, **k):
                raise _e

            engine._chat = failing_chat
            with mock.patch("traceback.print_exc"):
                result = engine.answer("What does the Quran say about patience?")
            assert result["status"] == "error" and result["error_code"] == code and result["message"], code


# ---- Ollama HTTP client -------------------------------------------------------- #
def test_ollama_client_error_handling():
    with tempfile.TemporaryDirectory() as tmp:
        engine = QuranQAEngine(load_config())
        engine.cfg.log_path = Path(tmp) / "log.jsonl"
        ok = mock.Mock(status_code=200)
        ok.json.return_value = {"message": {"content": "hi"}, "total_duration": 1}
        with mock.patch.object(engine_module.requests, "post", return_value=ok):
            assert engine._chat([{"role": "user", "content": "x"}]) == "hi"
        with mock.patch.object(engine_module.requests, "post", side_effect=requests.exceptions.ReadTimeout()):
            try:
                engine._chat([{"role": "user", "content": "x"}])
            except OllamaTimeout:
                pass
            else:
                raise AssertionError("a read timeout must raise OllamaTimeout")
        with mock.patch.object(engine_module.requests, "post", side_effect=requests.exceptions.ConnectionError("refused")), \
                mock.patch.object(engine, "_start_ollama", return_value=False):
            try:
                engine._chat([{"role": "user", "content": "x"}])
            except OllamaError:
                pass
            else:
                raise AssertionError("an unreachable server must raise OllamaError")
        bad = mock.Mock(status_code=500, text="server error")
        with mock.patch.object(engine_module.requests, "post", return_value=bad):
            try:
                engine._chat([{"role": "user", "content": "x"}])
            except OllamaError as error:
                assert "500" in str(error)
            else:
                raise AssertionError("HTTP 500 must raise OllamaError")


def test_ensure_llm_ready_messages():
    engine = QuranQAEngine(load_config())
    with mock.patch.object(engine, "_start_ollama", return_value=False), mock.patch.object(engine_module.shutil, "which", return_value=None):
        try:
            engine._ensure_llm_ready()
        except SetupError as error:
            assert error.code == "ollama_not_installed" and any("ollama.com" in s for s in error.fix)
        else:
            raise AssertionError
    with mock.patch.object(engine, "_start_ollama", return_value=True), mock.patch.object(engine, "_installed_models", return_value={"other:1b"}):
        try:
            engine._ensure_llm_ready()
        except SetupError as error:
            assert error.code == "model_missing" and "ollama pull llama3.1:8b" in " ".join(error.fix)
        else:
            raise AssertionError
    with mock.patch.object(engine, "_start_ollama", return_value=True), mock.patch.object(engine, "_installed_models", return_value={"llama3.1:8b"}):
        engine._ensure_llm_ready()


def test_status_report_without_heavy_packages():
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(tmp)
        engine._ensure_llm_ready = lambda: (_ for _ in ()).throw(SetupError("model_missing", "no model", ["pull it"]))
        status = engine.get_system_status()
        keys = [c["key"] for c in status["checks"]]
        assert keys == ["packages", "dataset", "index", "embedder", "llm"], keys
        assert status["ready"] is False
        assert next(c for c in status["checks"] if c["key"] == "dataset")["ok"] is True


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, function in tests:
        try:
            function()
            print(f"[ok]   {name}")
        except Exception as error:  # report every failure, not just the first
            failed += 1
            print(f"[FAIL] {name}: {type(error).__name__}: {error}")
    print(f"\n{len(tests) - failed} of {len(tests)} tests passed.")
    sys.exit(1 if failed else 0)
