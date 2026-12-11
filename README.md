# Quran-QA-RAG

Question answering on the Quran with Retrieval-Augmented Generation. You ask in English or Arabic;
the system finds the relevant verses (BGE-M3 + ChromaDB), has Llama 3 write a short answer from them
(through Ollama), and then checks every citation against the dataset before showing anything.
It refuses questions it cannot answer from the verses, asks for rulings (fatwas), or asks about Hadith
(not in the corpus).

## Set it up (about 20 minutes, once)

Run every command in a terminal opened **in this project folder**.

**1. Install the Python packages** (Python 3.10 or newer)

    pip install -r requirements.txt

**2. Install Ollama and the language model**

- Download Ollama from https://ollama.com/download and install it.
- Then download the model (about 5 GB, once):

      ollama pull llama3.1:8b

**3. Build the verse index** (once; 3 minutes with a GPU, 10-30 minutes without)

    python -m src.build_index

The first run downloads the search model BGE-M3 (about 2.3 GB). The index is saved in `chroma_db/`.

**4. Check everything**

    python -m src.check_setup

Each line says `OK` or `!!`, and every `!!` comes with the command that fixes it.
Add `--full` to also send one real question through the whole system.

**5. Start the interface**

    python app/gradio_app.py

The models load first (the terminal shows each step), then your browser opens the page.

## Using it

Type a question and press Enter. You get a short AI summary, labelled as model output, followed by the
cited verses in Arabic and English, each with its exact reference. Open **How this was checked** to see
which checks the answer passed and which verses were searched. If something is not set up, the
page tells you exactly what to fix, with no stack traces.

## Changing the pictures

The page uses two pictures from `app/assets/`: `hero.jpg` (behind the title) and `background.jpg`
(the page background, shown at the right edge). To change them, replace those files with your own
JPEGs of the same name (keep each under 500 KB) and restart the app. Use light pictures for
`hero.jpg`: the title text on it is dark.

## Speed: read this

Answers are written by Llama 3.1 8B. In the Phase 3 live runs, a GPU (Colab T4) answered in about 5
seconds, while a **CPU-only runtime needed about 430 seconds** for one answer. Without a GPU:

- expect minutes per question; the page shows progress, and the time limit is 10 minutes (`QURAN_LLM_TIMEOUT`);
- `QURAN_GROUNDING_CHECK=0` skips the second model call and halves the time, but removes one safeguard;
- or run the app on a GPU machine, for example Google Colab with a T4.

The status line at the top of the page shows whether Ollama is using the GPU or the CPU.

## Settings (all optional, environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `QURAN_LLM_MODEL` | `llama3.1:8b` | Ollama model name |
| `QURAN_LLM_TIMEOUT` | `600` | seconds to wait for one model reply |
| `QURAN_GROUNDING_CHECK` | `1` | `0` turns off the second verification call |
| `QURAN_RELEVANCE_THRESHOLD` | `0.521` | minimum similarity of the best verse (calibrated in notebook 06) |
| `QURAN_CHROMA_DIR` / `QURAN_COLLECTION` | `./chroma_db` / `quran_verses_bge_m3_ayatec_v2` | where the index is and its name |
| `QURAN_DATASET_CSV` | `data/processed/verses_preprocessed.csv` | verse dataset |
| `QURAN_DEVICE` | `auto` | `cuda`, `mps` or `cpu` for the search model |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | where Ollama listens |

Windows PowerShell example: `$env:QURAN_GROUNDING_CHECK="0"; python app/gradio_app.py`

## Problems

| You see | Do this |
|---|---|
| "No verse index was found" | `python -m src.build_index` |
| "Ollama is not installed" / "not answering" | install Ollama, or open the Ollama app, then press **Check system again** |
| "The language model has not been downloaded" | `ollama pull llama3.1:8b` |
| "The answer took too long" | no GPU: see **Speed** above |
| Index "does not match the dataset" | `python -m src.build_index --rebuild` |
| Package not installed | `pip install -r requirements.txt` |

## Tests (no GPU, no Ollama, no downloads)

    python tests/test_engine_offline.py
    python tests/test_ui_render.py

They use the real dataset and the real safeguard code with a fake retriever and fake model, so they
prove the program logic. Answer quality was measured in the Colab runs (`documentation/PHASE3_REPORT.md`).

## Project layout

- `app/gradio_app.py`: the web interface
- `src/quran_qa_engine.py`: the pipeline (loading, retrieval, Ollama, refusals, errors)
- `src/quran_safeguards.py`: prompts, guards and citation validation, taken unchanged from notebook 06
- `src/ui_render.py`: the HTML the interface displays
- `src/build_index.py`, `src/check_setup.py`: index builder and setup checker
- `notebooks/`: the original Phases 1-3 work; `documentation/`: the Phase 3 report
