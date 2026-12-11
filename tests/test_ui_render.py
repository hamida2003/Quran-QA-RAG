"""Tests for the HTML the interface shows (no Gradio needed): python tests/test_ui_render.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import ui_render as ui  # noqa: E402

BASE = {"question": "What does the Quran say about patience?", "language": "en", "citations": [], "retrieved": [],
        "relevance_threshold": 0.521, "model": "llama3.1:8b", "elapsed_seconds": 4.9, "fix": []}
EVIDENCE = [{"verse_id": "42:43", "similarity": 0.59}, {"verse_id": "90:17", "similarity": 0.574}]


def test_answered_shows_labelled_summary_and_verses():
    result = dict(BASE, status="answered", message="Patience is praised (42:43).", grounding_check={"supported": True},
                  citations=[{"verse_id": "42:43", "reference": "Surah 42, Ayah 43", "arabic_text": "وَلَمَن صَبَرَ", "english_text": "And whoever is patient"}],
                  retrieved=EVIDENCE)
    page = ui.render_result(result)
    for needle in ["Summary written by an AI model", "Verses cited", "Surah 42, Ayah 43", 'dir="rtl"', "وَلَمَن صَبَرَ",
                   "And whoever is patient", "cited", "0.521", "second check"]:
        assert needle in page, needle


def test_refusal_is_calm_and_arabic_is_rtl():
    result = dict(BASE, status="refused", refusal_category="out_of_corpus", language="ar", question="كيف أطبخ الكسكس؟",
                  message="عذرًا، لا يبدو أن هذا السؤال يتعلق بنصوص القرآن.", refusal_reason="Top-1 similarity 0.4 < 0.5")
    page = ui.render_result(result)
    assert "This does not look like a question about the Quran" in page
    assert 'dir="rtl"' in page and "جرّب موضوعًا" in page and "err" not in page.split("qa-card")[1].split('"')[0]


def test_error_shows_fix_steps_with_code_formatting():
    result = dict(BASE, status="error", error_code="index_missing", message="No verse index was found.",
                  fix=["Build the index once with: `python -m src.build_index`"])
    page = ui.render_result(result)
    assert "Setup needed" in page and "<code>python -m src.build_index</code>" in page and 'role="alert"' in page


def test_every_dynamic_value_is_escaped():
    evil = "<script>alert(1)</script>"
    for result in [dict(BASE, status="answered", question=evil, message=evil, retrieved=[],
                        citations=[{"verse_id": evil, "reference": evil, "arabic_text": evil, "english_text": evil}]),
                   dict(BASE, status="refused", refusal_category="x", question=evil, message=evil, refusal_reason=evil),
                   dict(BASE, status="error", question=evil, message=evil, fix=[evil])]:
        assert "<script>" not in ui.render_result(result)
    assert "<script>" not in ui.render_exception(ValueError(evil))


def test_status_ready_and_not_ready():
    ok = {"ready": True, "checks": [{"label": "Verse index", "ok": True, "detail": "6,236 verses", "fix": []}]}
    bad = {"ready": False, "checks": [{"label": "Language model", "ok": False, "detail": "missing", "fix": ["Run: `ollama pull llama3.1:8b`"]}]}
    assert "System ready" in ui.render_status(ok)
    page = ui.render_status(bad)
    assert "1 thing needs fixing" in page and "<code>ollama pull llama3.1:8b</code>" in page


def test_pictures_are_embedded_once_and_text_colours_are_fixed():
    assert ui.STYLE.count("data:image/jpeg;base64,") == 2, "hero.jpg and background.jpg, each embedded once"
    assert "var(--qa-hero-img)" in ui.STYLE and "var(--qa-page-img)" in ui.STYLE
    assert "color:#1b2a41 !important" in ui.STYLE, "hero text must stay dark on the light picture, also in dark mode"
    assert ui.STYLE.count("<style>") == 1 and ui.STYLE.count("</style>") == 1


def test_page_still_works_if_a_picture_is_missing():
    from unittest import mock
    with mock.patch.object(ui, "ASSETS_DIR", ui.ASSETS_DIR / "does-not-exist"):
        css = ui._picture_css()
    assert "data:image" not in css and ".gradio-container" in css


def test_about_section():
    page = ui.render_about()
    assert "About this site" in page and "6,236 verses" in page and 'dir="rtl"' in page and "<script" not in page


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print("[ok]  ", name)
        except Exception as e:
            failed += 1; print("[FAIL]", name, type(e).__name__, e)
    print(f"\n{len(tests)-failed} of {len(tests)} tests passed."); sys.exit(1 if failed else 0)
