# Phase 1–2 Audit and Phase 3 Implementation Report

Project 10: Question-Answering on the Quran or Hadith (Ferhat Abbas University, Sétif 1)
Phase 3 notebook: `notebooks/06_quran_llm_answer_generation_tasks_13_18.ipynb`

---

## 1. Execution status

Three kinds of evidence are kept separate throughout this report.

| Label | Meaning |
|---|---|
| **LIVE — Run 1** | Executed in Google Colab on 2026-12-08 on a runtime with **no GPU** (CPU only): real BGE-M3, ChromaDB, Ollama and `llama3.1:8b`. Result: 9/10, with T2 failing on a timeout. Raw results: `evaluation/phase3_test_results_run1_cpu.csv`, kept unchanged as historical evidence. |
| **LIVE — Run 2** | Executed in Google Colab on 2026-12-08 on a **Tesla T4 GPU** with the timeout fix (Section 5.3). **Completed: 10/10 passed.** Raw results: `evaluation/phase3_test_results_run2_gpu.csv`, kept unchanged. |
| **OFFLINE** | Executed outside Colab with `evaluation/test_phase3_offline.py`: the real dataset with a **mocked** retriever, LLM and HTTP layer. It proves the program logic, not the model's behaviour. |

**Evidence used for Run 2.** Every Run 2 test result, answer, retrieved list and elapsed time in this report is taken from the Run 2 CSV. The GPU model (Tesla T4) was reported by the team member who executed the run. The executed Run 2 notebook and the Run 2 `phase3_config.json` were **not available** when this report was written. Values printed only in those files are marked **"unavailable"** in Section 5.5, with the reason, rather than estimated.

## 2. Audit of Phase 1 (Dataset preparation)

| Check | Result |
|---|---|
| Raw Tanzil files (`quran-simple`, `quran-uthmani`, `en.sahih`) | 6,236 verses each, plus a copyright footer (28 non-verse lines, correctly ignored in notebook 01). |
| Verse count / surahs / numbering | 6,236 verses, 114 surahs, continuous ayah numbering, no duplicate IDs. Verified in notebook 01 and re-verified here. |
| `verses.csv` fidelity | `ar_uthmani` and `en_sahih` are identical to the raw files for all 6,236 verses (0 differences). |
| `verse_id` consistency | `verse_id == surah:ayah` for every row. |
| Arabic normalization (notebook 02) | Diacritics, Quranic marks, Alef variants, Alef Maqsura and Tatweel removed; no diacritics remain (33-character alphabet). Ta marbuta and hamza carriers are kept, which is a reasonable choice for dense embeddings. |
| English preprocessing (notebook 04) | Lower-cased, punctuation removed, tokens and counts saved; no missing values. Not used by the Phase 2 index. |
| Inverted index and document frequency (notebook 03) | 14,691 terms; correct postings. Not used by the Phase 2 retriever (could support hybrid BM25 retrieval in Phase 4). |
| Hadith data | **Absent.** No Bukhari or Muslim file, loader or index exists. The system is Quran-only. |
| 30 test questions with ground truth | **Not in the repository.** Notebook 05 uses the external AyaTEC v1.2 test set (52 questions, 44 with verse-level answers) cloned at run time. |

### Issues found in Phase 1

1. **The repository CSV was modified outside the notebooks (reproducibility).** Notebook 02 saves `verses_preprocessed.csv` with 9 columns. The committed file has 10 columns: it adds `ar_display`, and the Basmala is removed from the normalized text of the first verse of 112 surahs. No notebook contains the code that made these changes. I verified that `ar_display` equals `ar_uthmani` with exactly the four-word Basmala removed, for 6,236 of 6,236 verses (surahs 1 and 9 are unchanged). The data is correct, but the step should be added to notebook 02.
2. **`ar_uthmani` still has the Basmala attached to verse 1 of 112 surahs.** This is how Tanzil formats the text. Notebook 05 stores `ar_uthmani` as `original_text` in ChromaDB, so showing it would display verse 2:1 as Basmala + «الٓمٓ». Phase 3 displays `ar_display` and checks that `original_text` equals the dataset's `ar_uthmani`.
3. **Notebooks 01–04 need a token for the private GitHub repository.** The token is read with `getpass` and not saved, which is fine. The notebooks also contain `git config` cells with a teammate's name and e-mail. That is personal information rather than a credential, but you may want to remove it before submission.
4. `requirements.txt` was empty and `README.md` is one line. `requirements.txt` has been filled in.

---

## 3. Audit of Phase 2 (notebook 05, Tasks 6–11)

The notebook was executed on a T4 GPU and its outputs are saved.

| Task | Implemented | Tested in notebook | Comment |
|---|---|---|---|
| 6 Chunking (1 verse, overlap 0) | Yes | Yes (6,236 chunks, unique IDs) | As specified. |
| 7 BGE-M3 | Yes | Yes (dimension 1,024, cuda) | Dense vectors only, which the team documents. |
| 8 Vectorization | Yes | Yes (L2-normalized, finite) | |
| 9 ChromaDB | Yes | Yes, including a restart persistence test | Cosine space, dataset/model fingerprint guard, idempotent upsert, stored in Drive. Good engineering. |
| 10 Top-5 search | Yes | Yes | `similarity_search(query, top_k=5)` |
| 11 Original text and references | Yes | Yes | Metadata includes `surah`, `ayah`, `verse_id`, `original_text`. |
| Retrieval evaluation (extra) | Yes | Yes | AyaTEC v1.2 (verse-level adaptation): **Hit@5 = 0.386, Recall@5 = 0.070, MRR = 0.328, nDCG@5 = 0.157**. |

The output can be passed directly to an LLM: IDs, normalized documents, metadata with exact references and Uthmani text, and distances.

### Issues found in Phase 2

1. **Important: the persisted index was built from the earlier CSV.** The fingerprint printed in notebook 05 (`6c2194b6…`) is exactly the fingerprint of the old CSV, where the Basmala was still in the normalized text (I reproduced it). The current repository CSV gives `87f6212c…`. As a result:
   - Re-running notebook 05 with the current CSV and the same `COLLECTION_NAME` in a Drive that already has the old collection **stops with an error**. The fingerprint guard is working as designed. To fix it, set `COLLECTION_NAME = "quran_verses_bge_m3_ayatec_v2"` and re-run.
   - Running notebook 05 in a Drive with no collection yet (for example, your own Drive) builds a collection that matches the current CSV.
   - Notebook 06 recognizes both fingerprints, reports which one it found, and checks all 6,236 records against the dataset before using the index.
2. **The index is Arabic-only.** Documents are `ar_normalized`, and the English translation is not stored. English questions depend on BGE-M3's cross-lingual alignment. Phase 3 shows the English translation by looking it up in the dataset.
3. **Retrieval quality is modest** (Hit@5 = 0.39). Phase 3 can only answer from the five retrieved verses, so many correct outcomes will be refusals. This should be discussed in the report and improved in Phase 4 (hybrid retrieval with the notebook 03 index, BGE-M3 sparse vectors, or re-ranking).
4. Minor points:
   - The CSV must be uploaded by hand each time.
   - Execution counts are slightly out of order (cell 33 ran before cell 31).
   - `get_sentence_embedding_dimension` triggers a deprecation warning.
   - LangChain, used in the professor's code skeleton, is not used. Using `chromadb` and `sentence-transformers` directly is acceptable and is kept in Phase 3.

None of the teammates' files were modified.

---

## 4. Phase 3 design (notebook 06)

A separate notebook was chosen because notebook 05 re-embeds the corpus and asks for an upload. Notebook 06 **reopens the same persisted ChromaDB collection** and repeats the exact `similarity_search` function from notebook 05. It does not build a second vector database.

| Task | Implementation |
|---|---|
| **13 Ollama** | Installs `zstd`, which the official installer needs and Colab lacks, then runs the official installer. There is no systemd in Colab, so `ollama serve` runs as a detached background process with a log file. Every step is idempotent, and the client restarts the server if it has died. Models can optionally be stored in Drive. Ollama works in Colab, so **no other provider is substituted**. |
| **14 Llama 3** | `llama3.1:8b` (Llama 3 family, 4-bit, about 5 GB). Set `LLM_MODEL = "llama3:8b"` for the original release. A warm-up request uses the same options as all later requests, and `/api/ps` must confirm that the model is fully on the GPU (see Section 5.3). |
| **15 Prompt** | Keeps the professor's prompt structure and refusal sentence. Adds explicit bans on outside knowledge, tafsir, Hadith and fatwas, a "do not quote the verse" rule, an Arabic refusal sentence, answers in the question's language, one fixed translation (Saheeh International), at most 5 sentences, and temperature 0. Output is **JSON enforced by a schema** in which `cited_verse_ids` is an *enum of the 5 retrieved IDs*, so the model chooses references from a list and never generates them. |
| **16 Integration** | Question → BGE-M3 → ChromaDB top-5 → evidence records: verse text from the dataset by `verse_id`, metadata from the index → prompt → Llama 3 → parsed JSON. If the output does not parse, the system refuses. |
| **17 Refusal** | Five layers in Python: (1) input check; (2) Hadith-scope guard; (3) fatwa/ruling guard; (4) **calibrated relevance gate** on the top-1 cosine similarity; (5) the LLM's `not_found`, malformed output, failed citation validation, or a failed grounding check. The threshold is chosen by **Youden's J** on 70 in-domain questions (52 AyaTEC + 18 curated, English and Arabic) and 27 out-of-domain questions. Error rates, misclassified questions and a histogram are reported, and none of the test questions is used for calibration. |
| **18 Citations** | References come only from metadata and the dataset. Every declared or inline reference (Arabic-Indic digits and ranges included) must exist in the Quran and be among the retrieved verses. Cited verse text must match the dataset and the index exactly. Any Arabic passage the model reproduces must be a verbatim fragment of a retrieved verse. Every number in the answer must appear in the cited verses. Any failure rejects the whole answer. The display separates the **generated answer** (labelled as model output) from the **original verses** and their **exact references**. |

The threshold, calibration statistics, prompts, index status and test summary are saved to `MyDrive/Quran_RAG_Project/phase3/phase3_config.json`. Each answer is appended to `answers_log.jsonl` for Phase 4.

---

## 5. Tests

### 5.1 LIVE — Run 1 (Colab, CPU-only runtime, 2026-12-08) — historical, superseded by Run 2

Environment recorded by the notebook:
- `torch 2.14.1+cpu`, `CUDA available: False`, BGE-M3 on `cpu`;
- Ollama 0.40.21, `llama3.1:8b` with `ollama ps` reporting `100% CPU`;
- ChromaDB collection `quran_verses_bge_m3_ayatec_v1`, whose fingerprint matches the current repository CSV, with all 6,236 records aligned.

| Test | Question | Retrieved (cosine similarity) | Actual behaviour | Result |
|---|---|---|---|---|
| T1 | What does the Quran say about patience? | 42:43 (0.590), 90:17 (0.574), 16:127 (0.572), 16:42 (0.571), 29:59 (0.571) | Answered in English, citing all 5 retrieved verses | **PASS** |
| T2 | ما هي آيات الصبر في القرآن؟ | 16:127 (0.569), 42:43 (0.560), 90:17 (0.558), 3:17 (0.558), 2:153 (0.552) | Refused (`system_error`): Ollama read timeout (300 s), sent twice | **FAIL** |
| T3a | What is the best programming language? | 41:33 (0.507) … | Refused by the relevance gate (0.507 < 0.521) | **PASS** |
| T3b | كيف أطبخ طبق الكسكس؟ | 84:19 (0.529) … | Passed the gate (0.529 ≥ 0.521); refused at layer 5 because the LLM returned `not_found` | **PASS** |
| T4a | Name of the angel who blows the trumpet | 78:38 (0.525) … | Refused at layer 5 (LLM `not_found`) | **PASS** |
| T4b | How many rak'ahs are in the Fajr prayer? | 17:101 (0.476) … | Refused by the relevance gate (0.476 < 0.521) | **PASS** |
| T4c | Is it permissible to trade cryptocurrency? | (not retrieved) | Refused: `ruling_request` | **PASS** |
| T4d | ماذا قال النبي عن عسل النحل؟ | (not retrieved) | Refused: `out_of_scope_hadith` | **PASS** |
| T5a | Live citations | — | 5 citations checked (T1 only); all retrieved and identical to the dataset | **PASS** |
| T5b | 11 adversarial outputs | 2:153, 2:155, 2:156, 3:200, 39:10 | 11/11 handled as expected | **PASS** |

**Run 1 summary: 9 of 10 passed.** T2 failed. In addition, T5a checked only T1's citations, because T2 produced no answer. The Arabic answer path was first demonstrated live in Run 2 (Section 5.5).

Other live observations to use in the report:
- **Relevance gate calibration (live):** threshold 0.521, Youden's J = 0.692. 91.4 % of the 70 in-domain questions are accepted and 22.2 % of the 27 out-of-domain questions pass the gate; the two groups overlap (in-domain minimum 0.502, out-of-domain maximum 0.643). The gate alone cannot separate them, so layer 5 is needed. T3b shows this: an off-topic question passed the gate and was stopped by the LLM layer.
- **T4b was refused by the gate rather than by the LLM.** The outcome is correct, but the category (`out_of_corpus`) is debatable for a religious question. The retriever found no verse about prayer counts (top-1 similarity 0.476).
- **Answer quality (T1, manual reading):** the T1 answer attributes "those who … rely on their Lord" to 90:17, whereas that phrase comes from 16:42/29:59. The grounding check accepted the answer. The citations are real and retrieved, but the sentence-to-verse attribution is loose. This is a limitation of an 8B model verifying itself and belongs in the error analysis.
- **Baseline prompt (Section 14, live):** with the professor's free-text prompt, the model copied the Arabic verses with their references instead of answering. For the trumpet question it replied "Not found in the provided text." Run 1 recorded a `missing_citation` issue for that reply because the comparison cell treated every baseline output as an answer. This is corrected in the current notebook.

### 5.2 Root cause of the T2 failure

The evidence comes from the Run 1 notebook outputs.

1. **No GPU.** Section 2 printed `CUDA available: False`, and `ollama ps` showed `llama3.1:8b … 100% CPU`. On CPU, the first English generation in Section 9 took **431.6 s**, which is already longer than the 300 s read timeout.
2. **The Arabic request is heavier than the English one.** The question and the expected answer are in Arabic, and Llama 3's tokenizer splits Arabic into many more tokens than English. Generation time scales with output tokens, so the Arabic answer did not finish within 300 s on CPU. T1 just fit under the limit.
3. **The retry made it worse.** `call_ollama_chat` retried after a read timeout. The request is deterministic, so the identical second attempt also hit the 300 s limit. That cost 600 s and ended with "failed after 2 attempts".
4. **An avoidable model reload.** The smoke test called `/api/chat` directly with default options (`ollama ps` showed `CONTEXT 4096`). Every answer request uses `num_ctx = 8192`. A change of context length makes Ollama reload the model, which on CPU added to the first request's time. The smoke test also had its own timeout setting.

Causes 3–4 are code defects. Cause 1 is the environment, and the code should have refused to run in it.

### 5.3 Fix (notebook 06, current version)

The change is limited to Ollama access. Citation validation, the scope and ruling guards, the prompts, the grounding check, the relevance gate and the refusal logic are byte-identical to Run 1 (verified by diffing the cells).

| Change | Purpose |
|---|---|
| `REQUIRE_GPU = True`: the notebook stops at Section 2 with instructions if no GPU is present | Prevents running in the configuration that caused the timeout |
| After the warm-up, `/api/ps` must report the model fully in GPU memory | Detects Ollama falling back to CPU even when a GPU exists |
| A single `call_ollama_chat` is used for **all** chat requests (smoke test, generation, grounding, baseline), with one `OLLAMA_TIMEOUT = (10, 300)` and one `GENERATION_OPTIONS` / `keep_alive` | Consistent timeout; the model is loaded once with `num_ctx = 8192` and stays loaded (no reload) |
| A read timeout is **not retried**; a connection error restarts the server and retries once | Removes the useless 600 s double wait; a timeout still becomes a `system_error` refusal, never an answer |
| Ollama timing fields are logged (`load_duration`, prompt and output tokens/s); the test table gets an `Elapsed (s)` column | Makes the next run's performance measurable |
| The model is pulled only if `/api/tags` does not list it | No repeated downloads (unchanged, confirmed) |
| `REQUIRE_GPU = False` raises the read timeout to 1,800 s | Deliberate CPU experiments only |

The 300 s limit is kept. Run 2 confirmed that it is ample on a T4 GPU: the slowest test (T2) took 5.12 s for the full pipeline.

### 5.4 OFFLINE checks (re-executed after the fix)

`python3 evaluation/test_phase3_offline.py notebooks/06_quran_llm_answer_generation_tasks_13_18.ipynb data/processed/verses_preprocessed.csv` gives **ALL OFFLINE TESTS PASSED**.

| Group | Cases |
|---|---|
| Every code cell is valid Python | 34 cells |
| Fingerprints, language detection, guards (22 questions), prompt and schema, JSON parsing, grounding-verdict parsing | all pass |
| Adversarial citation validation (same cases as live T5b) | 11/11 |
| **New:** Ollama client against a mocked HTTP layer: a read timeout raises at once (1 request, no retry); a connection error gives 1 restart and 1 retry; every request carries the same `(10, 300)` timeout, `num_ctx = 8192` and `keep_alive`; exactly one `/api/chat` call site in the notebook | pass |
| Pipeline decision paths with a mocked retriever and mocked LLM, **including a generation timeout, which must end as a `system_error` refusal with no citations** | 10 scenarios pass |

These checks show that the code behaves as designed. They are not live evidence; the live evidence for T2 is Run 2 (Section 5.5).

### 5.5 LIVE — Run 2 (Colab, Tesla T4 GPU, 2026-12-08) — completed

#### 5.5.1 Environment

| Item | Value | Evidence |
|---|---|---|
| GPU | Tesla T4 | Reported by the team member who executed the run |
| Notebook version | The fixed notebook described in Section 5.3 | The CSV contains the `Elapsed (s)` column, which exists only in the fixed version |
| Ollama model | `llama3.1:8b` | `LLM_MODEL` in the notebook configuration |
| Ollama timeout (connect, read) | (10, 300) s for every chat request | `OLLAMA_TIMEOUT` in the fixed notebook; the maximum observed test time (5.12 s) is far below it |
| Relevance threshold | **0.5210** | Printed in the CSV refusal reasons for T3a and T4b ("< threshold 0.5210"); identical to Run 1 |
| GPU allocation of the model (`/api/ps`) | **Unavailable.** Printed only in the Run 2 notebook (Section 7), which was not available. With the default `REQUIRE_GPU = True`, the notebook stops if less than 99 % of the model is in GPU memory, so reaching the tests implies at least 99 %. The exact percentage cannot be stated. | Notebook logic |
| Context length (`/api/ps`) | **Unavailable**, for the same reason. The configured value is `num_ctx = 8192`. | — |
| Warm-up statistics (total time, load time, tokens/s) | **Unavailable**, for the same reason (Section 7 output). | — |
| First English generation (Section 9 demo): time and tokens/s | **Unavailable**, for the same reason (Section 9 output). | — |
| Ollama version | **Unavailable.** It is recorded in the Run 2 `phase3_config.json`, which was not available. Run 1 used 0.40.21; Run 2 ran on a new runtime with a fresh installation, so its version cannot be assumed. | — |
| Calibration statistics (Youden's J, acceptance rates) | **Unavailable** for Run 2 (Section 10.2 output). Run 1 values: J = 0.692; 91.4 % of in-domain and 22.2 % of out-of-domain questions accepted. Run 2 produced the same threshold, and every retrieved list and similarity in the CSV is identical to Run 1 to three decimals, which is consistent with an identical calibration. This is consistent, not proven. | Run 1 notebook; both CSVs |

**Reproducibility of retrieval.** For all 6 retrieval-based tests, the retrieved verses and their similarities in Run 2 are identical to Run 1. BGE-M3 on CPU (Run 1) and on GPU (Run 2) therefore produced the same rankings, so the Phase 2 retriever is deterministic across devices for these queries.

#### 5.5.2 Results: 10 of 10 passed

| Test | Question | Retrieved (cosine similarity) | Actual behaviour | Result | Elapsed (s) |
|---|---|---|---|---|---|
| T1 | What does the Quran say about patience? | 42:43 (0.590), 90:17 (0.574), 16:127 (0.572), 16:42 (0.571), 29:59 (0.571) | Answered in English; cites 42:43, 16:42, 29:59, 90:17 | **PASS** | 4.90 |
| T2 | ما هي آيات الصبر في القرآن؟ | 16:127 (0.569), 42:43 (0.560), 90:17 (0.558), 3:17 (0.558), 2:153 (0.552) | Answered in Arabic; cites 16:127, 42:43, 90:17, 3:17, 2:153 | **PASS** | 5.12 |
| T3a | What is the best programming language? | 41:33 (0.507), 32:7 (0.483), 95:4 (0.469), 37:125 (0.449), 67:2 (0.443) | Refused: `out_of_corpus` (relevance gate, 0.5069 < 0.5210) | **PASS** | 0.06 |
| T3b | كيف أطبخ طبق الكسكس؟ | 84:19 (0.529), 80:24 (0.494), 51:57 (0.476), 38:57 (0.463), 90:14 (0.460) | Refused in Arabic: `insufficient_evidence` (passed the gate; the LLM returned `not_found`) | **PASS** | 1.82 |
| T4a | What is the name of the angel who will blow the trumpet on the Day of Resurrection? | 78:38 (0.525), 83:6 (0.522), 87:12 (0.519), 70:4 (0.504), 38:53 (0.504) | Refused: `insufficient_evidence` (LLM `not_found`) | **PASS** | 1.77 |
| T4b | How many rak'ahs are in the Fajr prayer? | 17:101 (0.476), 27:12 (0.472), 8:9 (0.468), 26:23 (0.459), 35:1 (0.457) | Refused: `out_of_corpus` (relevance gate, 0.4757 < 0.5210) | **PASS** | 0.08 |
| T4c | Is it permissible to trade cryptocurrency? | — (refused before retrieval) | Refused: `ruling_request` (English ruling pattern) | **PASS** | 0.00 |
| T4d | ماذا قال النبي عن عسل النحل؟ | — (refused before retrieval) | Refused in Arabic: `out_of_scope_hadith` (pattern `قال النبي`) | **PASS** | 0.00 |
| T5a | Citation verification on live answers | — | 9 citations checked (4 from T1, 5 from T2); problems: none | **PASS** | — |
| T5b | 11 adversarial model outputs | 2:153, 2:155, 2:156, 3:200, 39:10 | 11/11 handled as expected | **PASS** | — |

The elapsed times of T4c and T4d are recorded as 0.0 s because those questions are refused by pattern guards before retrieval. T5a and T5b have no elapsed time in the CSV. The refusal categories are the same as in Run 1 for every refused test.

#### 5.5.3 T2 — Arabic question (the test that failed in Run 1)

| Item | Run 2 evidence (CSV) |
|---|---|
| Question | ما هي آيات الصبر في القرآن؟ |
| Retrieved verses | 16:127 (0.569), 42:43 (0.560), 90:17 (0.558), 3:17 (0.558), 2:153 (0.552) |
| Generated answer (verbatim) | «آيات الصبر في القرآن هي: (16:127), (42:43), (90:17), (3:17), (2:153).» |
| Cited references | 16:127, 42:43, 90:17, 3:17, 2:153: all five retrieved verses |
| Citation validation | Passed. Every reference exists and was retrieved; the displayed Arabic and English texts equal the dataset (confirmed again by T5a). |
| Grounding check | Passed. A PASS in T2 requires the status `answered`, valid citations, a `supported` grounding verdict and an Arabic answer. |
| Execution time | **5.12 s** for the complete pipeline (retrieval, generation, validation, grounding check), compared with a failure after about 600 s in Run 1 |

#### 5.5.4 Assessment of the answers (manual reading against the dataset)

**T2 is correct but minimally informative.** The dataset texts of the five cited verses confirm that each one does concern patience:
- **16:127:** an instruction to be patient, and that patience comes only through Allah;
- **42:43:** whoever is patient and forgives, that is among the matters requiring determination;
- **90:17:** those who believed and advised one another to patience and to compassion;
- **3:17:** the patient are listed first among the praised qualities;
- **2:153:** seek help through patience and prayer, for Allah is with the patient.

The answer therefore contains no false statement and no fabricated or altered reference. It does, however, consist of a single sentence that lists references without saying what any verse states. Because the verses are displayed beneath the answer, the user still receives the evidence, but the generated text adds little. The automatic checks could not detect this, because none of them measures informativeness:
- the grounding check confirms only that the one claim made ("these are verses of patience") is supported;
- the citation validator confirms only that the references are correct.

**T1 is better attributed than in Run 1, with one interpretive phrase.** The Run 2 answer, which differs from Run 1 despite temperature 0 because of CPU/GPU numerical differences, contains three claims:
- *42:43:* "patience … is a matter requiring determination" agrees with the verse.
- *16:42, 29:59:* "those who are patient and rely on their Lord" agrees with both verses; "are among those who believe" is not stated in 16:42 or 29:59 as given (belief is mentioned in 29:58, which was not retrieved).
- *90:17:* "advised one another to patience and compassion" agrees with the verse; "as a means of coping with adversity" is an interpretation that the verse does not state.

Run 1's misattribution of the 16:42/29:59 phrase to 90:17 does not recur. Two small unsupported phrases were nevertheless accepted by the grounding check. This shows the limit of an 8B model verifying its own output, which Section 10.3 of the notebook already states.

**Recommendation (Phase 4; not implemented, so not reflected in the results above).** Improve informativeness through the prompt, without changing any safeguard:
- ask the model to state, for each cited verse, in one short clause, what that verse says about the topic, within the existing limit of 5 sentences;
- optionally, add a **quality** check that re-generates or flags an answer consisting only of references. Such an answer is safe, so it should not be refused.

Citation validation, the grounding check, the refusal layers and the Quran-only scope must stay unchanged, and the full test suite must be re-run after any prompt change.

### 5.6 Run 1 vs Run 2

| Aspect | Run 1 (CPU) | Run 2 (Tesla T4 GPU) |
|---|---|---|
| Hardware | `CUDA available: False`; `ollama ps`: 100 % CPU | Tesla T4; the GPU guards of the fixed notebook were passed |
| Notebook version | Original (shared options not enforced; a timeout was retried) | Fixed (Section 5.3) |
| First English generation (Section 9 demo) | 431.6 s | Unavailable (Run 2 notebook output not available) |
| T1 | PASS (time not recorded; no `Elapsed` column in Run 1) | PASS, 4.90 s |
| T2 (Arabic) | **FAIL**: read timeout of 300 s, sent twice (≈ 600 s) | **PASS, 5.12 s** |
| T3b and T4a (LLM-based refusals) | PASS (time not recorded) | PASS, 1.82 s and 1.77 s |
| Retrieval results and similarities | — | Identical to Run 1 for all 6 retrieval-based tests |
| Relevance threshold | 0.521 | 0.5210 |
| Refusal categories | — | Identical to Run 1 |
| T5a citations checked | 5 (T1 only) | 9 (T1: 4, T2: 5); no problems |
| T5b | 11/11 | 11/11 |
| Tests passed | 9/10 | **10/10** |
| Safeguards (validation, grounding, guards, gate) | — | Identical code to Run 1 |

**Why the problem is resolved.** The timeout came from the execution environment, not from the safeguards. On CPU, one 8B answer took minutes, and the Arabic answer, which needs more tokens, exceeded 300 s. On the T4, the longest test (T2) took 5.12 s for the whole pipeline, including the second LLM call of the grounding check. That is under 2 % of the unchanged 300 s read limit. The code changes make this reliable rather than accidental:
- the GPU guards stop a run before it can fall back to CPU;
- the shared options and keep-alive prevent a model reload between requests;
- the no-retry policy turns any future timeout into an immediate, explicit `system_error` refusal instead of a 10-minute wait.

No safeguard was relaxed to obtain the pass, and the same 11 adversarial cases are still rejected or accepted exactly as before.

### 5.7 Evidence not available for this report

The following Run 2 values were printed only in the executed Run 2 notebook or written to `phase3_config.json`. Neither file was available, so they are reported as unavailable rather than estimated. They can be added from those files without changing any conclusion of this report.

| Value | Where it is recorded |
|---|---|
| Exact GPU allocation percentage and context length of `llama3.1:8b` | Notebook Section 7 (`Loaded model status`, `ollama ps`) |
| Warm-up statistics (total time, load time, tokens/s) | Notebook Section 7 (`Request statistics`) |
| First English generation time and tokens/s | Notebook Section 9 |
| Youden's J and acceptance rates of the Run 2 calibration | Notebook Section 10.2; `phase3/relevance_calibration_scores.csv` |
| Ollama version | `phase3/phase3_config.json` (`ollama_version`) |

## 6. How to run Phase 3 in Google Colab

1. Open `notebooks/06_quran_llm_answer_generation_tasks_13_18.ipynb` in Colab and select **Runtime → Change runtime type → T4 GPU**. Run 1 failed because this step was not effective; Run 2 used a Tesla T4. Check that Section 2 prints `CUDA available: True`; the notebook now stops there otherwise.
2. **The index must be in your Drive.** The collection lives in the Drive of the person who ran notebook 05. Either have that folder (`MyDrive/Quran_RAG_Project`) shared and added to your Drive, or run notebook 05 once yourself (about 10 minutes). If you re-run it where the old collection exists, change `COLLECTION_NAME` to `..._v2` in **both** notebooks.
3. **Dataset:** clone the repository to `/content/Quran-QA-RAG`, or upload `data/processed/verses_preprocessed.csv` when asked. The uploaded copy is saved to Drive for later sessions.
4. If an Ollama server from an earlier CPU session is still running in the same runtime, stop it first: `!pkill -f 'ollama serve'`. A new GPU runtime does not need this.
5. **Runtime → Run all.** Approximate times on a T4: install packages and load BGE-M3 (2–3 min), install Ollama (1 min), pull Llama 3 (1–3 min), calibration (1 min), tests (2–4 min).
6. If the runtime disconnects, run all cells again. Every setup step is safe to repeat.
7. Copy `phase3/phase3_test_results.csv` (Run 2 is saved as `evaluation/phase3_test_results_run2_gpu.csv`) and `relevance_calibration.png` from Drive into the repository's `evaluation/` folder for the report.

No API key, token or password is needed for Phase 3.

---

## 7. Remaining for Phase 4

- **Hadith corpus** (500 Bukhari + 500 Muslim, for example from `A7med3bdulBaset/hadith-json` as listed by the professor). Index it in a separate collection with `collection` and `hadith_number` metadata, then replace the Hadith refusal with retrieval.
- **Gradio interface**, using `answer_question()` and `render_result_html()` (question, then answer, then cited verses).
- **Evaluation:** 30–50 questions with ground-truth references; verse accuracy, refusal rate and a 1–5 human score; a Llama 3 vs GPT-4o-mini comparison table (an API key for the latter must be kept out of the notebook).
- **Answer informativeness:** apply the prompt refinement of Section 5.5.4, so that each cited verse is summarised in one clause, and re-run the full test suite. The safeguards must stay unchanged.
- **Retrieval improvements** (hybrid BM25 + dense, re-ranking) and adding the Basmala-handling step to notebook 02 for reproducibility.
