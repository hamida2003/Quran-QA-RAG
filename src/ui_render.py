"""HTML for the Quran QA interface. Pure Python (no Gradio), so it can be tested on its own.

Design notes
  * The verses are the product: large Naskh Arabic, with the exact reference.
  * The AI summary is labelled as model output and sits above the verses it cites.
  * A refusal is a normal outcome and is shown calmly; a system problem is shown
    differently and always says how to fix it.
  * Colours come from CSS variables, with a dark variant for Gradio's dark mode.
  * All text from the model, the user or the dataset is HTML-escaped.
"""
import base64
import html
import re
from pathlib import Path

from .quran_safeguards import detect_language

FONT_IMPORT = ("@import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700"
               "&family=Hanken+Grotesk:wght@400;500;600&display=swap');")

_BASE_STYLE = "<style>" + FONT_IMPORT + """
.qa-root{--ink:#1b2a41;--muted:#5a6678;--line:#d8dfe9;--card:#ffffff;--soft:#f3f6fa;
 --accent:#2a5d9f;--accent-soft:#e8f0fa;--ok:#1f7a4d;--warn:#855a10;--warn-soft:#fbf3e1;
 --err:#b42318;--err-soft:#fdecea;
 font-family:"Hanken Grotesk",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink);
 max-width:860px;margin:0 auto;line-height:1.55}
.dark .qa-root{--ink:#e7ecf3;--muted:#9eabbd;--line:#2c3a50;--card:#18212f;--soft:#1d2838;
 --accent:#86b6f0;--accent-soft:#1b2c45;--ok:#5fcf9a;--warn:#e6b85c;--warn-soft:#33291a;
 --err:#ff8b7d;--err-soft:#3a1e1b}
.qa-root *{box-sizing:border-box}
.qa-root h1{font-size:1.85rem;font-weight:600;margin:.2rem 0 .3rem;letter-spacing:-.01em}
.qa-root p{margin:.3rem 0}
.qa-lead{color:var(--muted);max-width:60ch}
.qa-ar{font-family:"Amiri","Noto Naskh Arabic","Scheherazade New","Traditional Arabic",serif}
.qa-status{display:flex;align-items:center;gap:.5rem;font-size:.92rem;margin-top:.8rem}
.qa-dot{width:.6rem;height:.6rem;border-radius:50%;background:var(--muted);flex:none}
.qa-status.ok .qa-dot{background:var(--ok)}.qa-status.bad .qa-dot{background:var(--err)}
.qa-checks{margin:.4rem 0 0;padding:.6rem .9rem;background:var(--soft);border-radius:8px;font-size:.9rem;list-style:none}
.qa-checks li{padding:.25rem 0}.qa-checks .no{color:var(--err);font-weight:600}.qa-checks .yes{color:var(--ok);font-weight:600}
.qa-root details>summary{cursor:pointer;color:var(--accent);font-size:.92rem}
.qa-root details>summary:focus-visible{outline:2px solid var(--accent);outline-offset:3px;border-radius:4px}
.qa-q{color:var(--muted);margin:1.1rem 0 .5rem;font-size:.95rem}
.qa-q span{color:var(--ink);font-weight:500}
.qa-answer{background:var(--accent-soft);border-radius:10px;padding:.9rem 1.1rem}
.qa-answer .tag{font-size:.82rem;color:var(--muted);margin-bottom:.3rem}
.qa-answer .body{font-size:1.05rem}
.qa-answer .body.qa-ar{font-size:1.3rem;line-height:2}
.qa-note{font-size:.84rem;color:var(--muted);margin:.5rem 0 0}
.qa-h2{font-size:1.05rem;font-weight:600;margin:1.4rem 0 .5rem}
.qa-verse{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:.9rem 1.1rem;margin:0 0 .7rem}
.qa-ref{font-weight:600;font-size:.95rem}.qa-ref small{color:var(--muted);font-weight:400;margin-inline-start:.4rem;font-variant-numeric:tabular-nums}
.qa-verse .ayah{font-size:1.75rem;line-height:2.15;text-align:right;margin:.35rem 0}
.qa-verse .en{color:var(--muted);font-size:.98rem}
.qa-card{border-radius:10px;padding:.9rem 1.1rem;border-inline-start:4px solid var(--warn);background:var(--warn-soft)}
.qa-card.err{border-color:var(--err);background:var(--err-soft)}
.qa-card .title{font-weight:600;margin-bottom:.25rem}
.qa-card .msg{font-size:1.02rem}.qa-card .msg.qa-ar{font-size:1.25rem;line-height:1.9}
.qa-card .tip{margin-top:.5rem;color:var(--muted);font-size:.93rem}
.qa-card ol{margin:.5rem 0 0;padding-inline-start:1.3rem}.qa-card li{margin:.2rem 0}
.qa-root code{background:var(--soft);border:1px solid var(--line);border-radius:5px;padding:.05rem .35rem;font-size:.88em}
.qa-table{width:100%;border-collapse:collapse;font-size:.9rem;margin-top:.4rem}
.qa-table th,.qa-table td{text-align:start;padding:.3rem .5rem;border-bottom:1px solid var(--line)}
.qa-table td.num{font-variant-numeric:tabular-nums}
.qa-empty{color:var(--muted);padding:1rem 0}
@media (max-width:600px){.qa-verse .ayah{font-size:1.5rem}.qa-root h1{font-size:1.5rem}}

.qa-hero{border-radius:16px;padding:2rem 1.6rem 1.6rem;color:#f2f6fc;background-color:#16365f;
 background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='64' height='64'%3E%3Cpath d='M32 6l6.5 15.5L54 28l-15.5 6.5L32 50l-6.5-15.5L10 28l15.5-6.5z' fill='none' stroke='%23ffffff' stroke-opacity='.09' stroke-width='1.2'/%3E%3C/svg%3E");
 text-align:center;margin-bottom:.4rem}
.qa-hero-ar{font-size:2.6rem;line-height:1.6;color:#ffffff}
.qa-hero h1{color:#fff;font-size:1.25rem;font-weight:500;opacity:.85;margin:0}
.qa-hero-lead{max-width:52ch;margin:.7rem auto 0;color:#cfdcf0}
.qa-pills{list-style:none;display:flex;flex-wrap:wrap;gap:.5rem;justify-content:center;padding:0;margin:1rem 0 0}
.qa-pills li{font-size:.84rem;border:1px solid rgba(255,255,255,.28);border-radius:999px;padding:.2rem .75rem;color:#e6eefb}
.qa-verse{border-inline-start:4px solid var(--accent)}
.qa-verse .ayah{text-align:center;font-size:2rem}
.gradio-container footer{display:none !important}
#qa-question textarea{font-size:1.1rem;line-height:1.6;unicode-bidi:plaintext;text-align:start}
.qa-chips{display:flex;flex-wrap:wrap;gap:.45rem}
.qa-chip{border-radius:999px !important;font-size:.88rem !important;padding:.25rem .9rem !important;min-width:0 !important;
 border:1px solid var(--line,#d8dfe9) !important;background:transparent !important;box-shadow:none !important}
.qa-chip:hover{border-color:#2a5d9f !important}
#qa-ask{min-height:3rem;font-size:1.05rem;font-weight:600}
@media (max-width:600px){.qa-hero-ar{font-size:2rem}.qa-verse .ayah{font-size:1.6rem}}

.qa-about{margin-top:2.4rem;padding:1.4rem 1.5rem;border-radius:14px;background:var(--card);border:1px solid var(--line)}
.qa-about h2{font-size:1.25rem;font-weight:600;margin:0 0 .5rem}
.qa-about-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:.9rem;margin-top:1rem}
.qa-about-grid div{background:var(--soft);border-radius:10px;padding:.8rem 1rem;font-size:.93rem}
.qa-about-grid b{display:block;margin-bottom:.2rem}
.qa-about-ar{margin-top:1rem;font-size:1.15rem;line-height:1.9;color:var(--muted)}
</style>"""


ASSETS_DIR = Path(__file__).resolve().parent.parent / "app" / "assets"


def _data_uri(filename):
    """Embed a picture from app/assets as a data URI; '' if the file is missing (the page still works)."""
    path = ASSETS_DIR / filename
    if not path.is_file():
        return ""
    kind = "png" if path.suffix.lower() == ".png" else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _picture_css():
    """Page background (background.jpg) and the picture behind the title (hero.jpg). Each is embedded once."""
    hero, page = _data_uri("hero.jpg"), _data_uri("background.jpg")
    css = """
.gradio-container{max-width:920px !important;margin-inline:auto !important}
gradio-app,.gradio-container{background:transparent !important}
.qa-chip{background:rgba(255,255,255,.78) !important;color:#1b2a41 !important}
.dark .qa-chip{background:rgba(24,33,47,.85) !important;color:#e7ecf3 !important}
"""
    if page:
        css += f''':root{{--qa-page-img:url("{page}")}}
body{{background-color:#d5cdc5 !important;background-repeat:no-repeat !important;background-position:right top !important;
 background-size:auto 100vh !important;background-attachment:fixed !important;
 background-image:linear-gradient(rgba(240,234,224,.4),rgba(240,234,224,.4)),var(--qa-page-img) !important}}
body.dark{{background-color:#111721 !important;
 background-image:linear-gradient(rgba(17,23,33,.9),rgba(17,23,33,.9)),var(--qa-page-img) !important}}
@media (max-width:700px){{body{{background-size:cover !important}}}}
'''
    if hero:
        css += f''':root{{--qa-hero-img:url("{hero}")}}
.qa-hero{{background-color:#eeebe6 !important;text-align:left !important;min-height:330px;padding:2.2rem 1.8rem !important;
 color:#1b2a41 !important;border:1px solid rgba(27,42,65,.14);
 background-image:linear-gradient(90deg,rgba(245,243,239,.97) 0%,rgba(245,243,239,.9) 46%,rgba(245,243,239,0) 80%),var(--qa-hero-img) !important;
 background-size:cover !important;background-position:right 78% !important}}
.qa-hero-text{{max-width:56%}}
.qa-hero-ar{{color:#16365f !important;text-align:left !important}}
.qa-hero h1{{color:#1b2a41 !important;opacity:1 !important}}
.qa-hero-lead{{color:#37425a !important;margin-left:0 !important;margin-right:0 !important}}
.qa-pills{{justify-content:flex-start !important}}
.qa-pills li{{color:#1b2a41 !important;border-color:rgba(27,42,65,.32) !important;background:rgba(255,255,255,.6)}}
@media (max-width:600px){{.qa-hero-text{{max-width:100%}}
 .qa-hero{{background-image:linear-gradient(rgba(245,243,239,.92),rgba(245,243,239,.84)),var(--qa-hero-img) !important}}}}
'''
    return css


STYLE = _BASE_STYLE.replace("</style>", _picture_css() + "</style>")

ERROR_TITLES = {
    "llm_timeout": "The answer took too long",
    "llm_error": "The language model did not respond",
    "unexpected": "Something went wrong",
}

CATEGORY_TITLES = {
    "invalid_input": "Check your question",
    "out_of_scope_hadith": "Hadith are not included",
    "ruling_request": "Rulings are not given here",
    "out_of_corpus": "This does not look like a question about the Quran",
    "insufficient_evidence": "The verses found do not answer this",
}

CATEGORY_TIPS = {
    "out_of_scope_hadith": {
        "en": "Try asking what the Quran itself says about the same topic.",
        "ar": "جرّب أن تسأل عمّا ورد في القرآن الكريم نفسه حول الموضوع.",
    },
    "out_of_corpus": {
        "en": "Try a topic, story or idea from the Quran, such as patience, Moses or charity.",
        "ar": "جرّب موضوعًا أو قصة أو معنى من القرآن، مثل الصبر أو موسى أو الصدقة.",
    },
    "insufficient_evidence": {
        "en": "Try asking about the broader topic, or rephrase the question.",
        "ar": "جرّب السؤال عن الموضوع بصورة أعمّ، أو أعد صياغة السؤال.",
    },
}


def _e(text):
    return html.escape(str(text if text is not None else ""))


def _dir(text):
    return "rtl" if detect_language(text) == "ar" else "ltr"


def _ar_class(text):
    return " qa-ar" if detect_language(text) == "ar" else ""


def _with_code(text):
    """Escape text, then turn `backtick` spans into <code>."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", _e(text))


def wrap(inner):
    return f'<div class="qa-root">{inner}</div>'


def render_header():
    return wrap(
        '<div class="qa-hero"><div class="qa-hero-text">'
        '<div class="qa-hero-ar qa-ar" dir="rtl" lang="ar">اسأل عن القرآن الكريم</div>'
        "<h1>Quran QA</h1>"
        '<p class="qa-hero-lead">Ask in English or Arabic. Every answer is built only from verses found in the '
        "Quran, and each verse is shown in full with its exact reference.</p>"
        '<ul class="qa-pills"><li>Verses quoted from the dataset</li><li>Citations checked by code</li>'
        "<li>Refuses what the Quran does not say</li></ul></div></div>"
    )


def render_about():
    """Small 'About this site' section shown at the end of the page."""
    return wrap(
        '<section class="qa-about" aria-labelledby="qa-about-title">'
        '<h2 id="qa-about-title">About this site</h2>'
        "<p>Quran QA is a university project on Retrieval-Augmented Generation. You ask a question, the system "
        "searches all 6,236 verses of the Quran for the closest ones, and a language model writes a short summary "
        "from those verses only. Code then checks every citation before anything is shown.</p>"
        '<div class="qa-about-grid">'
        "<div><b>Where the text comes from</b>Arabic text and the Saheeh International English translation from the "
        "Tanzil project. Verses shown on this page are copied from that dataset, never written by the model.</div>"
        "<div><b>What it will not do</b>It does not quote Hadith, give religious rulings (fatwas) or add commentary. "
        "When the verses do not answer a question, it says so instead of guessing.</div>"
        "<div><b>How far to trust it</b>The summary is written by an AI model and can be imperfect. Read the verses "
        "themselves, and ask a qualified scholar for religious guidance.</div>"
        "<div><b>Your questions</b>When the site runs on your own computer, questions stay on that computer. "
        "They are saved only in a local log file used to evaluate the project.</div>"
        "</div>"
        '<p class="qa-about-ar qa-ar" dir="rtl" lang="ar">هذا الموقع لا يُصدر فتاوى، وإنما يعرض الآيات المتعلقة بسؤالك.</p>'
        "</section>"
    )


def render_empty_state():
    return wrap('<p class="qa-empty">Your answer and the verses it is based on will appear here.</p>')


def render_prompt_missing():
    return wrap('<div class="qa-card"><div class="title">Type a question first</div>'
                '<div class="msg">For example: What does the Quran say about patience?</div></div>')


def render_status_loading():
    return wrap('<div class="qa-status"><span class="qa-dot"></span>Checking the system...</div>')


def render_status(status):
    checks = status["checks"]
    problems = [c for c in checks if not c["ok"]]
    rows = "".join(
        f'<li><span class="{"yes" if c["ok"] else "no"}">{"Ready" if c["ok"] else "Needs attention"}</span> '
        f'&nbsp;{_e(c["label"])}: {_e(c["detail"])}'
        + ("".join(f"<br>&nbsp;&nbsp;&nbsp;{_with_code(step)}" for step in c["fix"]) if not c["ok"] else "")
        + "</li>"
        for c in checks
    )
    if status["ready"]:
        head = '<div class="qa-status ok"><span class="qa-dot"></span>System ready</div>'
        return wrap(head + f'<details><summary>Show details</summary><ul class="qa-checks">{rows}</ul></details>')
    count = len(problems)
    head = (f'<div class="qa-status bad"><span class="qa-dot"></span>'
            f'{count} {"thing needs" if count == 1 else "things need"} fixing before questions can be answered</div>')
    return wrap(head + f'<ul class="qa-checks">{rows}</ul>')


def _question_line(result):
    return (f'<p class="qa-q">Question: <span dir="{_dir(result["question"])}">{_e(result["question"])}</span></p>')


def _verse_cards(citations):
    cards = []
    for c in citations:
        cards.append(
            '<div class="qa-verse">'
            f'<div class="qa-ref">{_e(c["reference"])}<small>{_e(c["verse_id"])}</small></div>'
            f'<div class="ayah qa-ar" dir="rtl" lang="ar">{_e(c["arabic_text"])}</div>'
            f'<div class="en" lang="en">{_e(c["english_text"])}</div></div>'
        )
    return "".join(cards)


def _details(result):
    cited = {c["verse_id"] for c in result.get("citations", [])}
    parts = []
    if result["status"] == "answered":
        checks = ["Every cited verse exists in the dataset and was among the verses retrieved for this question.",
                  "The Arabic and English text shown is copied from the dataset, not written by the model.",
                  "Numbers in the summary appear in the cited verses."]
        if result.get("grounding_check") and result["grounding_check"].get("supported"):
            checks.append("A second check found every statement supported by the cited verses.")
        parts.append("<p><b>Checks this answer passed</b></p><ul>" + "".join(f"<li>{_e(c)}</li>" for c in checks) + "</ul>")
    if result.get("retrieved"):
        rows = "".join(
            f'<tr><td>{_e(e["verse_id"])}</td><td class="num">{e["similarity"]:.3f}</td>'
            f'<td>{"cited" if e["verse_id"] in cited else ""}</td></tr>' for e in result["retrieved"])
        threshold = result.get("relevance_threshold")
        parts.append(
            "<p><b>Verses searched</b>"
            + (f" (a question needs a best match of at least {threshold:.3f} to be answered)" if threshold else "")
            + '</p><table class="qa-table"><tr><th>Verse</th><th>Similarity</th><th></th></tr>' + rows + "</table>")
    if result.get("refusal_reason") and result["status"] != "answered":
        parts.append(f'<p class="qa-note">Technical reason: {_e(result["refusal_reason"])}</p>')
    if result.get("elapsed_seconds") is not None:
        parts.append(f'<p class="qa-note">Took {result["elapsed_seconds"]} s using {_e(result.get("model"))}.</p>')
    return '<details style="margin-top:1rem"><summary>How this was checked</summary>' + "".join(parts) + "</details>"


def render_result(result):
    status = result.get("status")
    lang = result.get("language", "en")
    question = _question_line(result)

    if status == "answered":
        message = result["message"]
        return wrap(
            question
            + '<div class="qa-answer"><div class="tag">Summary written by an AI model from the verses below. '
              'It is not Quranic text.</div>'
              f'<div class="body{_ar_class(message)}" dir="{_dir(message)}">{_e(message)}</div></div>'
            + f'<h2 class="qa-h2">Verses cited</h2>{_verse_cards(result["citations"])}'
            + '<p class="qa-note">AI summaries can be imperfect. Read the verses themselves, '
              'and consult a qualified scholar for religious guidance.</p>'
            + _details(result)
        )

    if status == "refused":
        category = result.get("refusal_category")
        message = result["message"]
        tip = CATEGORY_TIPS.get(category, {}).get(lang)
        return wrap(
            question
            + f'<div class="qa-card"><div class="title">{_e(CATEGORY_TITLES.get(category, "No answer given"))}</div>'
              f'<div class="msg{_ar_class(message)}" dir="{_dir(message)}">{_e(message)}</div>'
            + (f'<div class="tip{_ar_class(tip)}" dir="{_dir(tip)}">{_e(tip)}</div>' if tip else "")
            + "</div>" + _details(result)
        )

    # status == "error": a system problem, not a judgement about the question
    code = result.get("error_code")
    title = ERROR_TITLES.get(code, "Setup needed")
    steps = "".join(f"<li>{_with_code(step)}</li>" for step in result.get("fix", []))
    return wrap(
        question
        + f'<div class="qa-card err" role="alert"><div class="title">{_e(title)}</div>'
          f'<div class="msg">{_e(result.get("message"))}</div>'
        + (f"<ol>{steps}</ol>" if steps else "") + "</div>"
    )


def render_exception(error):
    """Last-resort display if even the engine wrapper failed."""
    return wrap('<div class="qa-card err" role="alert"><div class="title">Something went wrong</div>'
                f'<div class="msg">{_e(type(error).__name__)}: {_e(error)}</div>'
                '<ol><li>Details are printed in the terminal where the app is running.</li></ol></div>')
