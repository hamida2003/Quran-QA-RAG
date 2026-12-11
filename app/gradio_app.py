"""Quran QA: Gradio web interface (Phase 4, Task 18).

Start it from the project folder:
    python app/gradio_app.py

Options:
    --no-warmup    open the page immediately; the models load on the first question
    --no-browser   do not open the browser automatically
    --share        create a temporary public link (anyone with the link can use your computer's model)
    --host, --port where to listen (default 127.0.0.1, first free port from 7860)
"""
import argparse
import inspect
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no network call at start-up

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr  # noqa: E402

from src import ui_render  # noqa: E402
from src.quran_qa_engine import ensure_utf8_console, get_engine  # noqa: E402

EXAMPLES = [
    "What does the Quran say about patience?",
    "ما هي الآيات التي تتحدث عن رحمة الله؟",
    "Which verses mention Moses and Pharaoh?",
    "What does the Quran say about kindness to parents?",
    "ماذا يقول القرآن عن الصدقة؟",
    "What is the name of the angel who will blow the trumpet?",
]


def ask(question, progress=gr.Progress()):
    """Run one question through the engine and return the HTML to display."""
    question = (question or "").strip()
    if not question:
        return ui_render.render_prompt_missing()
    try:
        result = get_engine().answer(question, on_stage=lambda fraction, text: progress(fraction, desc=text))
        return ui_render.render_result(result)
    except Exception as error:  # the engine does not raise; this is a safety net
        traceback.print_exc()
        return ui_render.render_exception(error)


def check_system():
    try:
        return ui_render.render_status(get_engine().get_system_status())
    except Exception as error:
        traceback.print_exc()
        return ui_render.render_exception(error)


THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Hanken Grotesk"), "system-ui", "sans-serif"],
)
# Gradio 6 takes theme/css in launch(); Gradio 4 and 5 take them in Blocks().
_LAUNCH_TAKES_STYLE = "css" in inspect.signature(gr.Blocks.launch).parameters


def build_interface():
    style = {} if _LAUNCH_TAKES_STYLE else {"theme": THEME}
    with gr.Blocks(title="Quran QA", **style) as demo:
        gr.HTML(ui_render.STYLE + ui_render.render_header())
        status = gr.HTML(ui_render.render_status_loading())
        recheck = gr.Button("Check system again", size="sm", variant="secondary")

        question = gr.Textbox(
            label="Your question",
            placeholder="Ask about the Quran, in English or Arabic. Press Enter to ask.",
            lines=1, max_lines=4, max_length=500, elem_id="qa-question",
        )
        with gr.Row():
            ask_button = gr.Button("Ask", variant="primary", scale=3, elem_id="qa-ask")
            clear_button = gr.Button("Clear", scale=1)
        gr.Markdown("**Try one of these**")
        with gr.Row(elem_classes="qa-chips"):
            chips = [gr.Button(text, size="sm", elem_classes="qa-chip") for text in EXAMPLES]
        answer = gr.HTML(ui_render.render_empty_state())
        gr.HTML(ui_render.render_about())

        gr.on(triggers=[ask_button.click, question.submit], fn=ask, inputs=question, outputs=answer,
              show_progress="full")
        for chip, text in zip(chips, EXAMPLES):
            chip.click(lambda t=text: t, None, question).then(ask, question, answer, show_progress="full")
        clear_button.click(lambda: ("", ui_render.render_empty_state()), None, [question, answer])
        recheck.click(check_system, None, status)
        demo.load(check_system, None, status)
    demo.queue(max_size=16)
    return demo


def main():
    ensure_utf8_console()
    parser = argparse.ArgumentParser(description="Quran QA web interface")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None, help="default: first free port from 7860")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if not args.no_warmup:
        print("Preparing the system. The first start can take several minutes (models are loaded once).\n")
        status = get_engine().warmup(print)
        print("\nSystem ready." if status["ready"] else
              "\nThe page will open anyway and show what still needs fixing.")
    demo = build_interface()
    extra = {"theme": THEME} if _LAUNCH_TAKES_STYLE else {}
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, inbrowser=not args.no_browser, **extra)


if __name__ == "__main__":
    main()
