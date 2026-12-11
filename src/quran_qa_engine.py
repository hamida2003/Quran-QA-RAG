"""Quran QA engine: the Phase 3 pipeline, packaged to run on a normal computer.

The interface (app/gradio_app.py) calls ``answer_question(question)``.  Everything
behind it follows notebook 06:

    question -> scope guards -> BGE-M3 -> ChromaDB top-5 -> relevance gate
             -> Llama 3 (JSON answer) -> citation validation -> grounding check

The safeguard logic itself lives, unchanged, in ``quran_safeguards.py``.  This file
adds what the notebook did with Colab-only code: locating the files, opening the
index, talking to a local Ollama server, and turning every possible failure into a
clear message instead of a crash.

Every setting can be overridden with an environment variable (see ``load_config``).
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

from .quran_safeguards import (
    GROUNDING_SCHEMA,
    NOT_FOUND_SENTENCE,
    REFUSAL_MESSAGES,
    build_answer_messages,
    build_answer_schema,
    build_grounding_messages,
    classify_question_scope,
    compute_dataset_fingerprint,
    detect_language,
    normalize_arabic,
    normalize_for_matching,
    parse_grounding_output,
    parse_llm_json,
    validate_llm_output,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_VERSION = "phase3-v1"

REQUIRED_COLUMNS = ["surah", "ayah", "verse_id", "ar_search", "ar_uthmani", "en_sahih", "ar_normalized"]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _env_bool(name, default):
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    # Verse dataset (source of truth for every displayed verse)
    dataset_path: Path = PROJECT_ROOT / "data" / "processed" / "verses_preprocessed.csv"
    expected_verse_count: int = 6236
    # Vector index (built by `python -m src.build_index`)
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    collection_name: str = "quran_verses_bge_m3_ayatec_v2"
    embedding_model: str = "BAAI/bge-m3"
    device: str = "auto"                     # auto = cuda, then mps (Apple), then cpu
    top_k: int = 5
    # Relevance gate: value calibrated in notebook 06 (Youden's J, section 10.2)
    relevance_threshold: float = 0.521
    # Local Ollama server and model
    llm_model: str = "llama3.1:8b"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_keep_alive: str = "30m"
    connect_timeout: int = 10
    read_timeout: int = 600                  # seconds; a CPU-only computer can need several minutes
    generation_options: dict = field(default_factory=lambda: {
        "temperature": 0.0, "top_p": 1.0, "seed": 42, "num_ctx": 8192, "num_predict": 512,
    })
    enable_grounding_check: bool = True
    # Log of every answer (for the Phase 4 evaluation)
    log_path: Path = PROJECT_ROOT / "logs" / "answers_log.jsonl"


def load_config():
    """Defaults from notebook 06, overridable with environment variables."""
    cfg = Config()
    env = os.environ.get
    if env("QURAN_DATASET_CSV"):
        cfg.dataset_path = Path(env("QURAN_DATASET_CSV")).expanduser()
    if env("QURAN_CHROMA_DIR"):
        cfg.chroma_dir = Path(env("QURAN_CHROMA_DIR")).expanduser()
    cfg.collection_name = env("QURAN_COLLECTION", cfg.collection_name)
    cfg.device = env("QURAN_DEVICE", cfg.device)
    cfg.llm_model = env("QURAN_LLM_MODEL", cfg.llm_model)
    cfg.ollama_url = env("OLLAMA_URL", cfg.ollama_url).rstrip("/")
    cfg.read_timeout = int(env("QURAN_LLM_TIMEOUT", cfg.read_timeout))
    cfg.relevance_threshold = float(env("QURAN_RELEVANCE_THRESHOLD", cfg.relevance_threshold))
    cfg.enable_grounding_check = _env_bool("QURAN_GROUNDING_CHECK", cfg.enable_grounding_check)
    if env("QURAN_LOG_PATH"):
        cfg.log_path = Path(env("QURAN_LOG_PATH")).expanduser()
    return cfg


def ensure_utf8_console():
    """Windows consoles default to a legacy encoding that cannot print Arabic."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class SetupError(RuntimeError):
    """Something the user must fix (missing file, Ollama not running...). Carries the fix steps."""

    def __init__(self, code, message, fix=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = list(fix or [])


class OllamaError(RuntimeError):
    pass


class OllamaTimeout(OllamaError):
    pass


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def load_verses(cfg):
    """Load and verify verses_preprocessed.csv. Returns (DataFrame, lookup by verse_id)."""
    path = Path(cfg.dataset_path)
    if not path.is_file():
        raise SetupError(
            "dataset_missing", f"The verse dataset was not found at {path}.",
            ["Check that data/processed/verses_preprocessed.csv is in the project folder.",
             "Or set the environment variable QURAN_DATASET_CSV to the file's location."])
    try:
        df = pd.read_csv(path, dtype={"verse_id": str}, encoding="utf-8-sig")
    except Exception as error:  # unreadable or corrupt file
        raise SetupError("dataset_invalid", f"The verse dataset could not be read: {error}",
                         ["Download data/processed/verses_preprocessed.csv again from the repository."])
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SetupError("dataset_invalid", f"The verse dataset is missing columns: {missing}.",
                         ["Use the verses_preprocessed.csv from the repository (notebook 02 output)."])
    for column in ["verse_id", "ar_search", "ar_uthmani", "en_sahih", "ar_normalized"]:
        df[column] = df[column].astype(str).str.strip()
    df["surah"] = df["surah"].astype(int)
    df["ayah"] = df["ayah"].astype(int)

    problems = []
    if len(df) != cfg.expected_verse_count:
        problems.append(f"expected {cfg.expected_verse_count} verses, found {len(df)}")
    if not df["verse_id"].is_unique:
        problems.append("duplicate verse IDs")
    if not (df["verse_id"] == df["surah"].astype(str) + ":" + df["ayah"].astype(str)).all():
        problems.append("verse_id does not match surah:ayah")
    if not df["surah"].between(1, 114).all():
        problems.append("surah numbers outside 1-114")

    # Display text: Uthmani text without the Basmala that Tanzil prefixes to verse 1 of surahs 2-8, 10-114.
    def without_injected_basmala(row):
        if row["ayah"] == 1 and row["surah"] not in (1, 9):
            return " ".join(row["ar_uthmani"].split(" ")[4:])
        return row["ar_uthmani"]

    expected_display = df.apply(without_injected_basmala, axis=1)
    if "ar_display" in df.columns:
        df["ar_display"] = df["ar_display"].astype(str).str.strip()
        if int((df["ar_display"] != expected_display).sum()):
            problems.append("ar_display differs from ar_uthmani beyond the Basmala")
    else:
        df["ar_display"] = expected_display
    if problems:
        raise SetupError("dataset_invalid", "The verse dataset failed its integrity checks: " + "; ".join(problems) + ".",
                         ["Use the unmodified verses_preprocessed.csv from the repository."])

    lookup = df.set_index("verse_id")[
        ["surah", "ayah", "ar_display", "ar_uthmani", "ar_search", "ar_normalized", "en_sahih"]
    ].to_dict(orient="index")
    return df, lookup


def _pick_device(requested):
    if requested and requested != "auto":
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class QuranQAEngine:
    def __init__(self, config=None):
        self.cfg = config or load_config()
        self._state_lock = threading.RLock()     # protects lazy loading
        self._answer_lock = threading.Lock()     # one answer at a time (one model, one GPU/CPU)
        self._df = None
        self.verse_lookup = None
        self._collection = None
        self._embedder = None
        self.device = None
        self.index_status = None
        self.last_ollama_stats = {}

    # ---- loading ---------------------------------------------------------- #
    def load_dataset(self):
        with self._state_lock:
            if self.verse_lookup is None:
                self._df, self.verse_lookup = load_verses(self.cfg)
            return self.verse_lookup

    def load_index(self):
        """Open the ChromaDB collection and run the notebook-06 verification (config, fingerprint, alignment)."""
        with self._state_lock:
            if self._collection is not None:
                return self._collection
            cfg = self.cfg
            lookup = self.load_dataset()
            try:
                import chromadb
            except ImportError:
                raise SetupError("dependency_missing", "The Python package 'chromadb' is not installed.",
                                 ["Run: `pip install -r requirements.txt`"])
            build_hint = "Build the index once with: `python -m src.build_index`"
            if not Path(cfg.chroma_dir).exists():
                raise SetupError("index_missing", f"No verse index was found at {cfg.chroma_dir}.", [build_hint])
            try:
                client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
                names = {item if isinstance(item, str) else item.name for item in client.list_collections()}
            except Exception as error:
                raise SetupError("index_invalid", f"The verse index could not be opened: {error}",
                                 ["Delete the folder " + str(cfg.chroma_dir) + " and rebuild: `python -m src.build_index`"])
            if cfg.collection_name not in names:
                found = f" Collections found: {sorted(names)}." if names else ""
                raise SetupError("index_missing", f"The collection '{cfg.collection_name}' does not exist.{found}",
                                 [build_hint, "Or set QURAN_COLLECTION to the name of an existing collection."])
            collection = client.get_collection(name=cfg.collection_name)
            meta = collection.metadata or {}
            rebuild = "Rebuild it: `python -m src.build_index --rebuild`"
            if meta.get("hnsw:space") != "cosine" or meta.get("embedding_model") != cfg.embedding_model:
                raise SetupError("index_invalid", "The index was built with different settings (not cosine / BGE-M3).", [rebuild])
            if collection.count() != cfg.expected_verse_count:
                raise SetupError("index_invalid", f"The index holds {collection.count()} verses instead of "
                                 f"{cfg.expected_verse_count} (an interrupted build?).", [rebuild])
            current = compute_dataset_fingerprint(self._df["verse_id"], self._df["ar_normalized"])
            legacy = compute_dataset_fingerprint(self._df["verse_id"], self._df["ar_search"].map(normalize_arabic))
            stored = meta.get("dataset_sha256")
            if stored == current:
                self.index_status = "matches the dataset"
            elif stored == legacy:
                self.index_status = "built from the earlier dataset revision (verse texts unchanged)"
            else:
                raise SetupError("index_stale", "The index does not match the verse dataset.", [rebuild])
            records = collection.get(include=["metadatas"])
            bad = []
            for verse_id, metadata in zip(records["ids"], records["metadatas"]):
                record = lookup.get(verse_id)
                if (record is None or metadata.get("verse_id") != verse_id
                        or int(metadata.get("surah")) != record["surah"] or int(metadata.get("ayah")) != record["ayah"]
                        or str(metadata.get("original_text", "")).strip() != record["ar_uthmani"]):
                    bad.append(verse_id)
            if bad or set(records["ids"]) != set(lookup):
                raise SetupError("index_invalid", f"{len(bad)} index records do not match the dataset.", [rebuild])
            self._collection = collection
            return collection

    def load_embedder(self):
        with self._state_lock:
            if self._embedder is not None:
                return self._embedder
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise SetupError("dependency_missing", "The Python package 'sentence-transformers' is not installed.",
                                 ["Run: `pip install -r requirements.txt`"])
            self.device = _pick_device(self.cfg.device)
            try:
                model = SentenceTransformer(self.cfg.embedding_model, device=self.device)
            except Exception as error:
                raise SetupError("embedding_model_unavailable",
                                 f"The search model {self.cfg.embedding_model} could not be loaded: {error}",
                                 ["The first run downloads about 2.3 GB, so an internet connection is needed once.",
                                  "Check your connection and free disk space, then start the app again."])
            model.max_seq_length = 512
            self._embedder = model
            return model

    def _ensure_ready(self):
        self.load_dataset()
        self.load_index()
        self.load_embedder()

    # ---- retrieval (notebook 05 / 06) ------------------------------------- #
    def retrieve(self, question, top_k=None):
        """Top-k verses with similarity = 1 - cosine distance; texts come from the dataset, not the LLM."""
        top_k = top_k or self.cfg.top_k
        self._ensure_ready()
        vector = self._embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0].astype(np.float32)
        results = self._collection.query(
            query_embeddings=[vector.tolist()], n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"])
        evidence = []
        for rank, (verse_id, metadata, distance) in enumerate(
                zip(results["ids"][0], results["metadatas"][0], results["distances"][0]), start=1):
            record = self.verse_lookup[verse_id]
            evidence.append({
                "rank": rank, "verse_id": verse_id,
                "surah": int(metadata["surah"]), "ayah": int(metadata["ayah"]),
                "similarity": round(1.0 - float(distance), 4), "cosine_distance": round(float(distance), 4),
                "arabic_text": record["ar_display"], "english_text": record["en_sahih"],
                "index_original_text": str(metadata["original_text"]).strip(),
            })
        return evidence

    # ---- Ollama ------------------------------------------------------------ #
    def _ollama_is_running(self, timeout=3):
        try:
            return requests.get(f"{self.cfg.ollama_url}/api/version", timeout=timeout).ok
        except requests.exceptions.RequestException:
            return False

    def _start_ollama(self, wait_seconds=40):
        """Start `ollama serve` in the background if the program is installed but not running."""
        if self._ollama_is_running():
            return True
        executable = shutil.which("ollama")
        if not executable:
            return False
        environment = os.environ.copy()
        environment["OLLAMA_KEEP_ALIVE"] = self.cfg.ollama_keep_alive
        host = urlparse(self.cfg.ollama_url).netloc
        if host:
            environment["OLLAMA_HOST"] = host
        options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "env": environment}
        if os.name == "nt":
            options["creationflags"] = 0x08000000 | 0x00000200   # no console window, own process group
        else:
            options["start_new_session"] = True
        try:
            subprocess.Popen([executable, "serve"], **options)
        except OSError:
            return False
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            if self._ollama_is_running():
                return True
            time.sleep(1)
        return False

    def _installed_models(self):
        response = requests.get(f"{self.cfg.ollama_url}/api/tags", timeout=10)
        response.raise_for_status()
        return {item["name"] for item in response.json().get("models", [])}

    def _ensure_llm_ready(self):
        model = self.cfg.llm_model
        if not self._start_ollama():
            if not shutil.which("ollama"):
                raise SetupError("ollama_not_installed", "Ollama is not installed (or is not on your PATH).",
                                 ["Install Ollama from https://ollama.com/download",
                                  f"Then download the model once: `ollama pull {model}`",
                                  "Restart this app."])
            raise SetupError("ollama_not_running", f"Ollama is installed but is not answering at {self.cfg.ollama_url}.",
                             ["Open the Ollama app, or run `ollama serve` in a terminal.",
                              "Then press Check system."])
        try:
            installed = self._installed_models()
        except requests.exceptions.RequestException as error:
            raise SetupError("ollama_not_running", f"Ollama did not list its models: {error}",
                             ["Restart Ollama, then press Check system."])
        if model not in installed and f"{model}:latest" not in installed:
            raise SetupError("model_missing", f"The language model {model} has not been downloaded.",
                             [f"Run once: `ollama pull {model}` (about 5 GB).", "Then press Check system."])

    def _loaded_model_gpu_share(self):
        """Share of the loaded model that sits in GPU memory (None if it is not loaded)."""
        try:
            running = requests.get(f"{self.cfg.ollama_url}/api/ps", timeout=5).json().get("models", [])
        except (requests.exceptions.RequestException, ValueError):
            return None
        model = self.cfg.llm_model
        entry = next((m for m in running if model in (m.get("name"), m.get("model"))), None)
        if entry is None or not entry.get("size"):
            return None
        return (entry.get("size_vram") or 0) / entry["size"]

    def _chat(self, messages, response_format=None, options=None):
        """Single entry point for every Ollama request (same options, keep-alive and timeout)."""
        cfg = self.cfg
        payload = {"model": cfg.llm_model, "messages": messages, "stream": False, "keep_alive": cfg.ollama_keep_alive,
                   "options": {**cfg.generation_options, **(options or {})}}
        if response_format is not None:
            payload["format"] = response_format
        timeout = (cfg.connect_timeout, cfg.read_timeout)
        for attempt in (1, 2):
            try:
                response = requests.post(f"{cfg.ollama_url}/api/chat", json=payload, timeout=timeout)
                break
            except requests.exceptions.ConnectionError as error:
                if attempt == 2 or not self._start_ollama():
                    raise OllamaError(f"Ollama is not reachable: {error}") from error
            except requests.exceptions.Timeout as error:
                raise OllamaTimeout(f"Ollama did not answer within {cfg.read_timeout} s.") from error
        if response.status_code != 200:
            raise OllamaError(f"Ollama returned HTTP {response.status_code}: {response.text[:300]}")
        data = response.json()
        self.last_ollama_stats = {k: data.get(k) for k in ("total_duration", "load_duration", "eval_count", "eval_duration")}
        return data["message"]["content"]

    def _warm_llm(self):
        self._chat([{"role": "user", "content": "Reply with exactly one word: ready"}], options={"num_predict": 5})

    # ---- the pipeline (notebook 06, section 12) ----------------------------- #
    def answer(self, question, top_k=None, relevance_threshold=None, enable_grounding_check=None, log=True, on_stage=None):
        """Answer one question. Never raises: failures come back as status 'error' with fix steps.

        Returned dict keys: status ('answered' | 'refused' | 'error'), message, citations, refusal_category,
        refusal_reason, retrieved, top_similarity, validation, grounding_check, elapsed_seconds, and for
        errors error_code and fix (a list of steps).
        """
        started = time.perf_counter()
        question_text = str(question or "").strip()
        language = detect_language(question_text)
        threshold = self.cfg.relevance_threshold if relevance_threshold is None else relevance_threshold
        grounding = self.cfg.enable_grounding_check if enable_grounding_check is None else enable_grounding_check
        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(), "question": question_text, "language": language,
            "status": None, "refusal_category": None, "refusal_reason": None, "message": None,
            "error_code": None, "fix": [], "llm_answer": None, "citations": [], "retrieved": [],
            "top_similarity": None, "relevance_threshold": threshold, "validation": None, "grounding_check": None,
            "llm_raw_output": None, "model": self.cfg.llm_model, "prompt_version": PROMPT_VERSION,
        }

        def stage(fraction, text):
            if on_stage:
                try:
                    on_stage(fraction, text)
                except Exception:
                    pass

        def finish(status, category=None, reason=None, message=None):
            result.update(status=status, refusal_category=category, refusal_reason=reason,
                          message=message if message is not None else REFUSAL_MESSAGES[category][language])
            result["elapsed_seconds"] = round(time.perf_counter() - started, 2)
            if log:
                self._append_to_log(result)
            return result

        def fail(code, message, fix=()):
            result["error_code"] = code
            result["fix"] = list(fix)
            return finish("error", reason=message, message=message)

        with self._answer_lock:
            try:
                stage(0.03, "Checking the question")
                category, reason = classify_question_scope(question_text)          # layers 1-3
                if category:
                    return finish("refused", category, reason)

                stage(0.08, "Checking that the language model is ready")
                self._ensure_llm_ready()

                stage(0.15, "Searching the Quran")
                evidence = self.retrieve(question_text, top_k=top_k)
                result["retrieved"] = evidence
                result["top_similarity"] = evidence[0]["similarity"]
                if evidence[0]["similarity"] < threshold:                           # layer 4
                    return finish("refused", "out_of_corpus",
                                  f"Top-1 similarity {evidence[0]['similarity']:.4f} < threshold {threshold:.4f}.")

                stage(0.35, "Writing the answer from the retrieved verses")
                messages = build_answer_messages(question_text, evidence, language)
                schema = build_answer_schema([item["verse_id"] for item in evidence])
                raw_output = self._chat(messages, response_format=schema)
                result["llm_raw_output"] = raw_output
                parsed = parse_llm_json(raw_output)

                if parsed is None:                                                  # layer 5
                    return finish("refused", "insufficient_evidence", "LLM output was not valid JSON (fail-closed).")
                result["llm_answer"] = parsed["answer"]
                if parsed["status"] == "not_found" or self._is_not_found_text(parsed["answer"]):
                    return finish("refused", "insufficient_evidence",
                                  "The LLM reported that the verses do not answer the question.")

                stage(0.7, "Checking every citation against the dataset")
                validation = validate_llm_output(parsed, evidence, self.verse_lookup, question_text)
                result["validation"] = validation
                if not validation["is_valid"]:
                    details = "; ".join(f"{i['type']} ({i['detail']})" for i in validation["issues"])
                    return finish("refused", "insufficient_evidence", "Citation validation failed: " + details)

                if grounding:
                    stage(0.8, "Verifying that each statement is supported by the verses")
                    cited_ids = {c["verse_id"] for c in validation["citations"]}
                    cited = [e for e in evidence if e["verse_id"] in cited_ids]
                    verdict = parse_grounding_output(
                        self._chat(build_grounding_messages(question_text, parsed["answer"], cited),
                                   response_format=GROUNDING_SCHEMA))
                    result["grounding_check"] = verdict
                    if not verdict["supported"]:
                        return finish("refused", "insufficient_evidence",
                                      "Grounding check found unsupported statements: "
                                      + "; ".join(verdict["unsupported_statements"]))

                result["citations"] = validation["citations"]
                stage(1.0, "Done")
                return finish("answered", message=parsed["answer"])

            except SetupError as error:
                return fail(error.code, error.message, error.fix)
            except OllamaTimeout:
                return fail("llm_timeout",
                            f"The language model did not answer within {self.cfg.read_timeout} seconds.",
                            ["Without a GPU, Llama 3 8B can need several minutes per answer.",
                             "Run on a computer or Colab runtime with a GPU, or raise QURAN_LLM_TIMEOUT.",
                             "Setting QURAN_GROUNDING_CHECK=0 halves the time but removes one safeguard."])
            except OllamaError as error:
                return fail("llm_error", f"The language model request failed: {error}",
                            ["Check that Ollama is running (`ollama ps`), then press Check system."])
            except Exception as error:  # last resort: never show a stack trace to the user
                traceback.print_exc()
                return fail("unexpected", f"Unexpected error: {type(error).__name__}: {error}",
                            ["The full details are in the terminal where the app is running."])

    @staticmethod
    def _is_not_found_text(answer):
        normalized = normalize_for_matching(answer)
        return any(normalize_for_matching(sentence) in normalized for sentence in NOT_FOUND_SENTENCE.values())

    def _append_to_log(self, result):
        try:
            path = Path(self.cfg.log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
        except OSError as error:
            print("Warning: could not write the answer log:", error)

    # ---- status and warm-up -------------------------------------------------- #
    def get_system_status(self):
        """Cheap health check for the interface. Does not load the search model."""
        checks = []

        def add(key, label, ok, detail, fix=None):
            checks.append({"key": key, "label": label, "ok": bool(ok), "detail": detail, "fix": list(fix or [])})

        missing = [m for m in ("chromadb", "sentence_transformers", "torch") if importlib.util.find_spec(m) is None]
        add("packages", "Python packages", not missing,
            "all installed" if not missing else "missing: " + ", ".join(missing),
            ["Run: `pip install -r requirements.txt`"] if missing else None)
        try:
            lookup = self.load_dataset()
            add("dataset", "Verse dataset", True, f"{len(lookup):,} verses loaded")
            dataset_ok = True
        except SetupError as error:
            add("dataset", "Verse dataset", False, error.message, error.fix)
            dataset_ok = False
        if not dataset_ok:
            add("index", "Verse index", False, "cannot be checked until the dataset loads")
        else:
            try:
                collection = self.load_index()
                add("index", "Verse index", True, f"{collection.count():,} verses indexed ({self.index_status})")
            except SetupError as error:
                add("index", "Verse index", False, error.message, error.fix)
        add("embedder", "Search model (BGE-M3)", True,
            f"loaded on {self.device}" if self._embedder is not None else "loads on the first question (about a minute)")
        try:
            self._ensure_llm_ready()
            share = self._loaded_model_gpu_share()
            if share is None:
                note = "ready (loads into memory on the first question)"
            elif share >= 0.99:
                note = "ready, running on the GPU"
            elif share <= 0.01:
                note = "ready, running on the CPU: expect minutes per answer"
            else:
                note = "ready, partly on the GPU"
            add("llm", f"Language model ({self.cfg.llm_model})", True, note)
        except SetupError as error:
            add("llm", f"Language model ({self.cfg.llm_model})", False, error.message, error.fix)
        return {"ready": all(c["ok"] for c in checks), "checks": checks}

    def warmup(self, log=print):
        """Load everything before the first question so that question is not the slow one."""
        problems = []

        def run(label, function):
            log(f"{label} ...")
            started = time.perf_counter()
            try:
                function()
            except SetupError as error:
                problems.append(error)
                log(f"  PROBLEM: {error.message}")
                return False
            log(f"  done in {time.perf_counter() - started:.0f} s")
            return True

        data_ok = run("Loading the verse dataset", self.load_dataset)
        index_ok = data_ok and run("Opening and checking the verse index", self.load_index)
        if index_ok:
            run("Loading the search model (the first run downloads about 2.3 GB)", self.load_embedder)
        llm_ok = run("Checking Ollama and the language model", self._ensure_llm_ready)
        if llm_ok:
            try:
                log("Loading the language model into memory ...")
                self._warm_llm()
            except OllamaError as error:
                log(f"  PROBLEM: {error}")
        for error in problems:
            log("\nTo fix: " + error.message)
            for step in error.fix:
                log("  - " + step.replace("`", ""))
        return self.get_system_status()


_ENGINE = None
_ENGINE_LOCK = threading.Lock()


def get_engine():
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = QuranQAEngine()
        return _ENGINE


def answer_question(question, **kwargs):
    """Entry point used by the interface (and by evaluation scripts)."""
    return get_engine().answer(question, **kwargs)
