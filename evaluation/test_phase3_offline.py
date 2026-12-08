"""Offline tests for notebook 06: runs the pure-logic cells on the real dataset with a mocked retriever/LLM.

Usage (from the repository root):
    python3 evaluation/test_phase3_offline.py notebooks/06_quran_llm_answer_generation_tasks_13_18.ipynb data/processed/verses_preprocessed.csv
Requires only pandas, numpy and requests (no GPU, no Ollama). Retriever, LLM and HTTP layer are mocked.
"""
import ast
import json
import sys
import types

import pandas as pd

notebook_path, csv_path = sys.argv[1], sys.argv[2]
notebook = json.load(open(notebook_path, encoding="utf-8"))
code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]

# 1. Every code cell must be valid Python (IPython magics removed).
for index, cell in enumerate(code_cells):
    source = "".join(cell["source"])
    python_only = "\n".join(line for line in source.split("\n") if not line.lstrip().startswith(("%", "!")))
    ast.parse(python_only)
print(f"[ok] {len(code_cells)} code cells parse as valid Python")

# 2. Execute offline-testable cells on the real dataset.
captured = []
ns = {
    "__name__": "__main__",
    "MAX_QUESTION_CHARS": 500, "MAX_ANSWER_SENTENCES": 5, "pd": pd,
    "display": lambda obj: captured.append(obj), "test_rows": [],
}
import numpy as np
ns["np"] = np
df = pd.read_csv(csv_path, dtype={"verse_id": str})
for column in ["verse_id", "ar_search", "ar_uthmani", "en_sahih", "ar_normalized", "ar_display"]:
    df[column] = df[column].astype(str).str.strip()
ns["verse_lookup"] = df.set_index("verse_id")[
    ["surah", "ayah", "ar_display", "ar_uthmani", "ar_search", "ar_normalized", "en_sahih"]].to_dict(orient="index")

offline_cells = [c for c in code_cells if "offline_testable" in c["metadata"].get("tags", [])]
for cell in offline_cells:
    exec("".join(cell["source"]), ns)
print(f"[ok] executed {len(offline_cells)} offline-testable cells")
lookup = ns["verse_lookup"]

# 3. Fingerprints reproduce notebook 05's stored value (legacy) and the current CSV.
fp_current = ns["compute_dataset_fingerprint"](df.verse_id, df.ar_normalized)
fp_legacy = ns["compute_dataset_fingerprint"](df.verse_id, df.ar_search.map(ns["normalize_arabic"]))
assert fp_legacy == "6c2194b61e6cb3aa1929fc9e5d66a5183f445637693a9ad7d613a966a6e84a40", fp_legacy
assert fp_current.startswith("87f6212c")
print("[ok] legacy fingerprint == notebook 05 collection fingerprint; current CSV fingerprint differs as reported")

# 4. Language detection
detect = ns["detect_language"]
assert detect("What does the Quran say about patience?") == "en"
assert detect("ما هي آيات الصبر في القرآن؟") == "ar"
print("[ok] language detection")

# 5. Scope / ruling guards
classify = ns["classify_question_scope"]
expectations = {
    "What does the Quran say about patience?": None,
    "ما هي آيات الصبر في القرآن؟": None,
    "What did the prophet Musa say to Pharaoh?": None,
    "Which verses mention al-Masjid al-Haram?": None,
    "ما هي الآيات التي تذكر المسجد الحرام؟": None,
    "هل ذكر المسجد الحرام في القرآن؟": None,
    "What is the name of the angel who will blow the trumpet on the Day of Resurrection?": None,
    "How many rak'ahs are in the Fajr prayer?": None,
    "What is the best programming language?": None,
    "ما هي الآيات التي تتحدث عن رحمة الله؟": None,
    "What did the Prophet say about honey?": "out_of_scope_hadith",
    "What did the Prophet (PBUH) say about honey?": "out_of_scope_hadith",
    "ماذا قال النبي عن عسل النحل؟": "out_of_scope_hadith",
    "ما هي أحاديث الصبر على المرض؟": "out_of_scope_hadith",
    "Find hadiths in Sahih Bukhari about prayer": "out_of_scope_hadith",
    "Is it permissible to trade cryptocurrency?": "ruling_request",
    "هل الموسيقى حرام؟": "ruling_request",
    "ما حكم صلاة الجماعة؟": "ruling_request",
    "هل يجوز الصيام في السفر؟": "ruling_request",
    "Give me a fatwa on music": "ruling_request",
    "": "invalid_input",
    "x" * 600: "invalid_input",
}
for question, expected in expectations.items():
    actual = classify(question)[0]
    assert actual == expected, (question[:60], expected, actual)
print(f"[ok] scope/ruling guards: {len(expectations)} cases")

# 6. Prompt and schema
evidence = ns["build_evidence_from_ids"](["2:153", "2:155", "2:156", "3:200", "39:10"], lookup,
                                         {"2:153": 0.71, "2:155": 0.69, "2:156": 0.66, "3:200": 0.65, "39:10": 0.64})
messages = ns["build_answer_messages"]("ما هي آيات الصبر في القرآن؟", evidence, "ar")
assert "Arabic (Modern Standard Arabic)" in messages[0]["content"]
assert "لم يرد ذلك في النصوص المقدمة." in messages[0]["content"]
assert messages[1]["content"].endswith("Answer (with verse numbers):")
assert "Reference: 2:153" in messages[1]["content"] and lookup["2:153"]["ar_display"] in messages[1]["content"]
schema = ns["build_answer_schema"]([e["verse_id"] for e in evidence])
assert schema["properties"]["cited_verse_ids"]["items"]["enum"] == ["2:153", "2:155", "2:156", "3:200", "39:10"]
print("[ok] prompt construction and JSON schema")

# 7. JSON parsing (fail closed)
parse = ns["parse_llm_json"]
assert parse('{"status":"answered","answer":"x (2:153)","cited_verse_ids":["2:153"]}')["status"] == "answered"
assert parse('Sure! {"status":"not_found","answer":"Not found in the provided text.","cited_verse_ids":[]}')["status"] == "not_found"
for bad in ["no json", '{"status":"maybe","answer":"x","cited_verse_ids":[]}', '{"status":"answered","answer":3}', None, "[]"]:
    assert parse(bad) is None, bad
print("[ok] LLM output parsing")

# 8. Grounding verdict parsing
pg = ns["parse_grounding_output"]
assert pg('{"supported": true, "unsupported_statements": []}')["supported"] is True
assert pg('{"supported": true, "unsupported_statements": ["Israfil"]}')["supported"] is False
assert pg("garbage")["supported"] is False
print("[ok] grounding verdict parsing (fail closed)")

# 9. Citation validation: adversarial suite from the notebook
adversarial = ns["run_adversarial_citation_tests"](lookup)
print(adversarial.to_string())
assert adversarial["passed"].all()
assert adversarial.loc[adversarial.case == "range containing unretrieved verse", "issues"].item() == "unretrieved_reference"
print(f"[ok] adversarial citation tests: {int(adversarial['passed'].sum())}/{len(adversarial)}")

# 10. Number words
assert ns["number_to_words"](40) == "forty" and ns["number_to_words"](950) == "nine hundred and fifty"
v = ns["validate_llm_output"]
ev = ns["build_evidence_from_ids"](["29:14"], lookup)
ok = v({"status": "answered", "answer": "Noah remained among them 1000 years minus 50 years (29:14).", "cited_verse_ids": ["29:14"]}, ev, lookup)
assert ok["is_valid"], ok["issues"]
bad = v({"status": "answered", "answer": "Noah remained 1000 years (29:14) and had 3 sons.", "cited_verse_ids": ["29:14"]}, ev, lookup)
assert [i["detail"] for i in bad["issues"]] == ["'3' does not appear in the cited verses"], bad["issues"]
bad950 = v({"status": "answered", "answer": "Noah lived 950 years (29:14).", "cited_verse_ids": ["29:14"]}, ev, lookup)
assert not bad950["is_valid"]   # 950 is derived arithmetic, not stated in the translation: rejected (conservative)
print("[ok] number grounding ('a thousand', 'fifty' matched as words; derived 950 and invented 3 rejected)")

# 11. Threshold selection
choose = ns["choose_relevance_threshold"]
result = choose([0.62, 0.58, 0.55, 0.49], [0.41, 0.45, 0.50])
assert result["threshold"] == 0.525 and result["youden_j"] == 0.75, result
result = choose([0.7, 0.6], [0.4, 0.3])
assert result["perfectly_separable"] and result["threshold"] == 0.5 and result["youden_j"] == 1.0, result
print("[ok] threshold selection (Youden J, lowest threshold on ties)")

# 11b. Ollama client: one timeout for all requests, no retry on read timeout, restart+retry on connection error
import requests as real_requests
client_cell = next(c for c in code_cells if "def call_ollama_chat" in "".join(c["source"]))
assert sum("def call_ollama_chat" in "".join(c["source"]) for c in code_cells) == 1, "call_ollama_chat must be defined once"
all_code = "\n".join("".join(c["source"]) for c in code_cells)
assert all_code.count("/api/chat") == 1, "every chat request must go through call_ollama_chat"
assert "REQUEST_TIMEOUT_SECONDS" not in all_code
config_cell = "".join(code_cells[0]["source"])
client_ns = {"requests": real_requests, "LLM_MODEL": "llama3.1:8b", "OLLAMA_URL": "http://127.0.0.1:11434",
             "OLLAMA_KEEP_ALIVE": "30m", "OLLAMA_TIMEOUT": (10, 300),
             "GENERATION_OPTIONS": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 512}}
exec("".join(client_cell["source"]), client_ns)
posts, restarts = [], []


class FakeResponse:
    status_code = 200
    text = ""

    def json(self):
        return {"message": {"content": "ready"}, "total_duration": 2e9, "load_duration": 1e9,
                "prompt_eval_count": 100, "prompt_eval_duration": 5e8, "eval_count": 30, "eval_duration": 1e9}


def make_post(behaviour):
    def fake_post(url, json=None, timeout=None):
        posts.append({"url": url, "payload": json, "timeout": timeout})
        action = behaviour.pop(0)
        if action == "read_timeout":
            raise real_requests.exceptions.ReadTimeout("Read timed out. (read timeout=300)")
        if action == "connection_error":
            raise real_requests.exceptions.ConnectionError("refused")
        return FakeResponse()
    return fake_post


client_ns["start_ollama_server"] = lambda: restarts.append(1)
fake_requests = types.SimpleNamespace(post=None, exceptions=real_requests.exceptions)
client_ns["requests"] = fake_requests

fake_requests.post = make_post(["read_timeout", "ok"])
try:
    client_ns["call_ollama_chat"]([{"role": "user", "content": "x"}])
    raise AssertionError("a read timeout must raise OllamaError")
except client_ns["OllamaError"] as error:
    assert "did not answer within 300 s" in str(error)
assert len(posts) == 1 and restarts == [], "read timeout must not be retried"

posts.clear()
fake_requests.post = make_post(["connection_error", "ok"])
assert client_ns["call_ollama_chat"]([{"role": "user", "content": "x"}], options={"num_predict": 5}) == "ready"
assert len(posts) == 2 and restarts == [1]
assert all(p["timeout"] == (10, 300) for p in posts)
assert posts[0]["payload"]["options"]["num_ctx"] == 8192 and posts[0]["payload"]["options"]["num_predict"] == 5
assert posts[0]["payload"]["keep_alive"] == "30m"
assert "30.0 tok/s" in client_ns["format_ollama_stats"]()

posts.clear(); restarts.clear()
fake_requests.post = make_post(["connection_error", "connection_error"])
try:
    client_ns["call_ollama_chat"]([{"role": "user", "content": "x"}])
    raise AssertionError("expected OllamaError")
except client_ns["OllamaError"]:
    pass
assert len(posts) == 2 and restarts == [1]
ns["OllamaError"] = client_ns["OllamaError"]
print("[ok] Ollama client: shared (connect, read) timeout and options; read timeout not retried; one restart on connection error")

# 12. Full pipeline with mocked retrieval and mocked LLM
pipeline_cell = next(c for c in code_cells if "def answer_question" in "".join(c["source"]))
llm_script = {}
logged = []


def fake_retrieve(question, top_k=5):
    if "programming" in question or "الكسكس" in question:
        return ns["build_evidence_from_ids"](["96:4", "55:4", "2:31", "20:114", "68:1"], lookup,
                                             {"96:4": 0.41, "55:4": 0.40, "2:31": 0.39, "20:114": 0.38, "68:1": 0.37})
    return evidence


def fake_chat(messages, response_format=None, **kwargs):
    if "fact-checking" in messages[0]["content"]:
        return llm_script.get("verifier", '{"supported": true, "unsupported_statements": []}')
    return llm_script["answer"]


ns.update(
    retrieve_evidence=fake_retrieve, call_ollama_chat=fake_chat, append_to_log=logged.append,
    TOP_K=5, ENABLE_GROUNDING_CHECK=True, LLM_MODEL="llama3.1:8b", PROMPT_VERSION="phase3-v1",
    RELEVANCE_THRESHOLD=0.5, time=__import__("time"), datetime=__import__("datetime").datetime,
    timezone=__import__("datetime").timezone,
)
generate_cell = next(c for c in code_cells if "def generate_grounded_answer" in "".join(c["source"]))
generate_source = "".join(generate_cell["source"]).split("raw_demo = ")[0]
exec(generate_source, ns)
ns["call_ollama_chat"] = fake_chat
verify_cell = next(c for c in code_cells if "def verify_answer_grounding" in "".join(c["source"]))
exec("".join(verify_cell["source"]), ns)
exec("".join(pipeline_cell["source"]), ns)
ns["append_to_log"] = logged.append
answer = ns["answer_question"]

llm_script["answer"] = json.dumps({"status": "answered", "answer": "Believers are told to seek help through patience and prayer, and Allah is with the patient (2:153). The patient are given good tidings (2:155).", "cited_verse_ids": ["2:153", "2:155"]})
r = answer("What does the Quran say about patience?")
assert r["status"] == "answered" and [c["verse_id"] for c in r["citations"]] == ["2:153", "2:155"], r
assert r["citations"][0]["arabic_text"] == lookup["2:153"]["ar_display"]
html_out = ns["render_result_html"](r)
assert "GENERATED ANSWER" in html_out and "Surah 2, Ayah 153" in html_out
r = answer("What is the best programming language?")
assert r["status"] == "refused" and r["refusal_category"] == "out_of_corpus", r["refusal_reason"]
r = answer("كيف أطبخ طبق الكسكس؟")
assert r["refusal_category"] == "out_of_corpus" and detect(r["message"]) == "ar"
llm_script["answer"] = json.dumps({"status": "not_found", "answer": "Not found in the provided text.", "cited_verse_ids": []})
r = answer("How many rak'ahs are in the Fajr prayer?")
assert r["refusal_category"] == "insufficient_evidence"
llm_script["answer"] = json.dumps({"status": "answered", "answer": "The angel Israfil will blow the trumpet (2:153).", "cited_verse_ids": ["2:153"]})
llm_script["verifier"] = json.dumps({"supported": False, "unsupported_statements": ["The angel is named Israfil."]})
r = answer("What is the name of the angel who will blow the trumpet on the Day of Resurrection?")
assert r["refusal_category"] == "insufficient_evidence" and "Israfil" in r["refusal_reason"], r
llm_script.pop("verifier")
llm_script["answer"] = json.dumps({"status": "answered", "answer": "See (2:999).", "cited_verse_ids": ["2:153"]})
r = answer("What does the Quran say about patience?")
assert r["refusal_category"] == "insufficient_evidence" and "nonexistent_reference" in r["refusal_reason"]
llm_script["answer"] = "not json at all"
r = answer("What does the Quran say about patience?")
assert r["refusal_category"] == "insufficient_evidence" and "JSON" in r["refusal_reason"]
r = answer("Is it permissible to trade cryptocurrency?")
assert r["refusal_category"] == "ruling_request" and r["retrieved"] == []
r = answer("ماذا قال النبي عن عسل النحل؟")
assert r["refusal_category"] == "out_of_scope_hadith" and detect(r["message"]) == "ar"
def timing_out_chat(messages, response_format=None, **kwargs):
    raise ns["OllamaError"]("Ollama did not answer within 300 s.")
ns["call_ollama_chat"] = timing_out_chat
r = answer("ما هي آيات الصبر في القرآن؟")
assert r["status"] == "refused" and r["refusal_category"] == "system_error" and r["citations"] == []
ns["call_ollama_chat"] = fake_chat
assert len(logged) == 10
print("[ok] integrated pipeline decision paths with mocked retriever/LLM (10 scenarios, incl. a generation timeout → system_error refusal, never an answer)")
print("ALL OFFLINE TESTS PASSED")
