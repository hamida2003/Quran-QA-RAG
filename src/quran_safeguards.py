"""Quran QA safeguards: the pure-Python logic of the Phase 3 pipeline.

This file is generated from notebooks/06_quran_llm_answer_generation_tasks_13_18.ipynb
(cells 7, 22, 25, 28, 35 and 38) WITHOUT modification, so that the interface runs exactly
the code that passed the Phase 3 tests (10/10 live, plus the offline tests).

It needs only the standard library. It contains:
  * Arabic normalisation and language detection          (cell 7)
  * the prompts and the JSON schema for the LLM          (cell 22)
  * parsing of the LLM output                            (cell 25)
  * Hadith / religious-ruling guards and refusal texts   (cell 28)
  * the grounding-check prompt                           (cell 35)
  * exact citation validation                            (cell 38)

Do not edit by hand: change the notebook, or write new code in quran_qa_engine.py.
"""
import json
import re

MAX_QUESTION_CHARS = 500   # notebook 06, Section 1
MAX_ANSWER_SENTENCES = 5   # notebook 06, Section 1


# ======================================================================
# Notebook 06, cell 7: text utilities
# ======================================================================
import re
import hashlib

ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ARABIC_LETTER_PATTERN = re.compile(r"[ء-يٱ-ۓ]")
LATIN_LETTER_PATTERN = re.compile(r"[A-Za-z]")


def normalize_arabic(text):
    """Normalization from notebook 02 (team implementation, unchanged)."""
    text = re.sub(r"[ً-ٰٟ]", "", text)   # diacritics
    text = re.sub(r"[ۖ-ۭ]", "", text)          # Quranic annotation and pause marks
    text = re.sub(r"[أإآٱ]", "ا", text)                  # Alef variants
    text = text.replace("ى", "ي")                        # Alef Maqsura
    text = text.replace("ـ", "")                         # Tatweel
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_for_matching(text):
    """Arabic normalization + lower-case + punctuation removal, for pattern matching."""
    text = normalize_arabic(str(text).translate(ARABIC_INDIC_DIGITS))
    text = re.sub(r"[^ء-ي0-9A-Za-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def detect_language(text):
    """Return 'ar' if Arabic letters dominate, otherwise 'en'."""
    arabic_count = len(ARABIC_LETTER_PATTERN.findall(str(text)))
    latin_count = len(LATIN_LETTER_PATTERN.findall(str(text)))
    if arabic_count + latin_count == 0:
        return "en"
    return "ar" if arabic_count >= latin_count else "en"


def compute_dataset_fingerprint(verse_ids, texts):
    """Same fingerprint definition as notebook 05 (verse_id <TAB> normalized text)."""
    payload = "\n".join(f"{verse_id}\t{text}" for verse_id, text in zip(verse_ids, texts))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

# ======================================================================
# Notebook 06, cell 22: prompts and schema
# ======================================================================
PROFESSOR_BASELINE_PROMPT = """You are a respectful assistant. Answer ONLY using the verses below.
Cite the exact verse number (surah:ayah). Do not interpret.
If the answer is not in the verses, say: "Not found in the provided text."

Verses:
{verses}

Question: {question}

Answer (with verse numbers):"""

NOT_FOUND_SENTENCE = {
    "en": "Not found in the provided text.",
    "ar": "لم يرد ذلك في النصوص المقدمة.",
}
LANGUAGE_NAMES = {"en": "English", "ar": "Arabic (Modern Standard Arabic)"}

SYSTEM_PROMPT_TEMPLATE = """You are a respectful assistant for a Quran question-answering system.
You receive numbered Quranic verses retrieved from a fixed dataset. Each verse has its exact reference (surah:ayah), its Arabic text, and one English translation (Saheeh International).

Rules:
1. Answer ONLY using the verses provided. Do not use outside knowledge, tafsir (commentary), Hadith, history, or personal opinion.
2. Do not interpret. State only what the verses say explicitly. Never issue a religious ruling (fatwa), and never say whether something is permitted or forbidden unless a verse states it in those words.
3. Cite every verse you use with its exact reference, written as (surah:ayah), copied from the "Reference" field. Never cite a reference that is not in the list.
4. Do not quote, copy, or rewrite the Arabic verse text. The system displays the original verses separately.
5. If the verses do not answer the question, or answering would require any information not stated in them (for example a name, a number, a date, or a detail of practice), set "status" to "not_found" and set "answer" to exactly: {not_found_sentence}
6. Use respectful language. Refer to God as Allah and mention prophets respectfully.
7. Write the answer in {language_name}, in at most {max_sentences} sentences.
8. Return only a JSON object with the keys "status" ("answered" or "not_found"), "answer", and "cited_verse_ids" (the references you used)."""

USER_PROMPT_TEMPLATE = """Verses:
{verses}

Question: {question}

Answer (with verse numbers):"""


def format_verses_for_prompt(evidence):
    blocks = []
    for item in evidence:
        blocks.append(
            f"[{item['rank']}] Reference: {item['verse_id']}\n"
            f"Arabic: {item['arabic_text']}\n"
            f"English (Saheeh International): {item['english_text']}"
        )
    return "\n\n".join(blocks)


def build_answer_messages(question, evidence, language):
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        not_found_sentence=NOT_FOUND_SENTENCE[language],
        language_name=LANGUAGE_NAMES[language],
        max_sentences=MAX_ANSWER_SENTENCES,
    )
    user_prompt = USER_PROMPT_TEMPLATE.format(verses=format_verses_for_prompt(evidence), question=question)
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def build_answer_schema(allowed_verse_ids):
    """JSON schema passed to Ollama; references can only be chosen from the retrieved IDs."""
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["answered", "not_found"]},
            "answer": {"type": "string"},
            "cited_verse_ids": {
                "type": "array",
                "items": {"type": "string", "enum": list(allowed_verse_ids)},
            },
        },
        "required": ["status", "answer", "cited_verse_ids"],
    }

# ======================================================================
# Notebook 06, cell 25: LLM output parsing
# ======================================================================
import json


def parse_llm_json(content):
    """Parse the model output into {status, answer, cited_verse_ids}; return None if invalid."""
    if not isinstance(content, str):
        return None
    candidates = [content]
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        status = data.get("status")
        answer = data.get("answer")
        cited = data.get("cited_verse_ids", [])
        if status not in ("answered", "not_found") or not isinstance(answer, str):
            return None
        if not isinstance(cited, list) or not all(isinstance(item, str) for item in cited):
            return None
        return {"status": status, "answer": answer.strip(), "cited_verse_ids": cited}
    return None

# ======================================================================
# Notebook 06, cell 28: scope guards and refusal messages
# ======================================================================
HADITH_PATTERNS = [
    r"\b(ال)?احاديث\b",
    r"\b(ال)?حديث\s+(ال)?(نبوي|شريف|صحيح)",
    r"\bحديث\s+(عن\s+)?(النبي|الرسول|رسول\s+الله)",
    r"\bقال\s+(النبي|الرسول|رسول\s+الله)",
    r"\bالسن[ةه]\s+النبوي[ةه]\b",
    r"\bالبخاري\b",
    r"\bصحيح\s+مسلم\b",
    r"\bhadiths?\b",
    r"\bahadith\b",
    r"\bsunnah\b",
    r"\bbukhari\b",
    r"\bsahih\s+muslim\b",
    r"\b(the\s+)?(prophet|messenger)(\s+muhammad)?(\s+(pbuh|saw|saws|sas))?\s+(say|said|says|teach|taught)\b",
]

RULING_PATTERNS = [
    r"\bما\s+(هو\s+)?حكم\b",
    r"\bما\s+الحكم\b",
    r"\bحكم\s+(ال)?شرع",
    r"\bهل\s+(يجوز|تجوز|يحل|تحل|يحرم|تحرم|يباح|يصح)\b",
    r"^هل\b.*\b(حلال|حرام|جائز|مباح|مكروه)$",
    r"\bفتوي\b|\bفتاوي\b|\bافتني\b|\bافتوني\b",
    r"\bfatwas?\b",
    r"\bruling\s+(on|about|of|for)\b",
    r"\bwhat\s+is\s+the\s+(islamic\s+)?(ruling|verdict|hukm)\b",
    r"^(is|are|can|may|am|do|does|should)\b.*\b(halal|haram|permissible|impermissible|forbidden|allowed|lawful|unlawful|sin|sinful|prohibited)\b",
]

COMPILED_HADITH_PATTERNS = [re.compile(pattern) for pattern in HADITH_PATTERNS]
COMPILED_RULING_PATTERNS = [re.compile(pattern) for pattern in RULING_PATTERNS]


def classify_question_scope(question):
    """Return (category, reason) for questions refused before retrieval, or (None, None)."""
    text = str(question or "").strip()
    if not text:
        return "invalid_input", "The question is empty."
    if len(text) > MAX_QUESTION_CHARS:
        return "invalid_input", f"The question exceeds {MAX_QUESTION_CHARS} characters."
    normalized = normalize_for_matching(text)
    for pattern in COMPILED_HADITH_PATTERNS:
        if pattern.search(normalized):
            return "out_of_scope_hadith", f"Hadith request detected (pattern: {pattern.pattern})."
    for pattern in COMPILED_RULING_PATTERNS:
        if pattern.search(normalized):
            return "ruling_request", f"Religious-ruling request detected (pattern: {pattern.pattern})."
    return None, None


REFUSAL_MESSAGES = {
    "invalid_input": {
        "en": "Please enter a question about the Quran (maximum 500 characters).",
        "ar": "يُرجى كتابة سؤال عن القرآن الكريم (500 حرف كحد أقصى).",
    },
    "out_of_scope_hadith": {
        "en": "I'm sorry, but this system currently contains only the text of the Quran. Hadith collections "
              "(such as Sahih al-Bukhari and Sahih Muslim) are not part of its corpus, so I cannot answer "
              "questions about Hadith.",
        "ar": "عذرًا، يحتوي هذا النظام حاليًا على نص القرآن الكريم فقط، ولا تتضمن قاعدة بياناته كتب الحديث "
              "(مثل صحيح البخاري وصحيح مسلم)، لذلك لا أستطيع الإجابة عن الأسئلة المتعلقة بالأحاديث.",
    },
    "ruling_request": {
        "en": "I'm sorry, but this system does not issue religious rulings (fatwas). Please consult a qualified "
              "scholar. You may instead ask what the Quran says about a topic.",
        "ar": "عذرًا، هذا النظام لا يُصدر أحكامًا شرعية أو فتاوى. يُرجى الرجوع إلى أهل العلم المختصين. "
              "ويمكنك بدلًا من ذلك أن تسأل عمّا ورد في القرآن الكريم حول موضوع معيّن.",
    },
    "out_of_corpus": {
        "en": "I'm sorry, but this question does not appear to be related to the Quranic text available in this "
              "system, so I cannot answer it.",
        "ar": "عذرًا، لا يبدو أن هذا السؤال يتعلق بنصوص القرآن الكريم المتاحة في هذا النظام، لذلك لا أستطيع الإجابة عنه.",
    },
    "insufficient_evidence": {
        "en": "Not found in the provided text. The retrieved verses do not explicitly contain the information "
              "needed to answer this question, so no answer is given.",
        "ar": "لم يرد ذلك في النصوص المقدمة. الآيات المسترجعة لا تتضمن بشكل صريح المعلومات اللازمة للإجابة عن "
              "هذا السؤال، لذلك لن تُقدَّم إجابة.",
    },
    "system_error": {
        "en": "I'm sorry, the answer could not be generated because of a technical problem. Please try again.",
        "ar": "عذرًا، تعذّر توليد الإجابة بسبب مشكلة تقنية. يُرجى المحاولة مرة أخرى.",
    },
}

# ======================================================================
# Notebook 06, cell 35: grounding check prompt
# ======================================================================
GROUNDING_SYSTEM_PROMPT = """You are a strict fact-checking assistant.
Decide whether EVERY statement in the ANSWER is explicitly supported by the VERSES.
Faithful paraphrases of what a verse says count as supported. General or background knowledge does not count as support. Names, numbers, dates, practices or details that do not appear in the verses are unsupported.
Return only a JSON object with the keys "supported" (true or false) and "unsupported_statements" (a list of the unsupported statements; empty if none)."""

GROUNDING_SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "unsupported_statements": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["supported", "unsupported_statements"],
}


def build_grounding_messages(question, answer, cited_evidence):
    user_prompt = (f"VERSES:\n{format_verses_for_prompt(cited_evidence)}\n\n"
                   f"QUESTION: {question}\n\nANSWER: {answer}")
    return [{"role": "system", "content": GROUNDING_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]


def parse_grounding_output(content):
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return {"supported": False, "unsupported_statements": ["verifier output was not valid JSON"]}
    if not isinstance(data, dict) or not isinstance(data.get("supported"), bool):
        return {"supported": False, "unsupported_statements": ["verifier output had an invalid format"]}
    statements = data.get("unsupported_statements") or []
    statements = [str(item) for item in statements] if isinstance(statements, list) else [str(statements)]
    # Fail closed: a 'supported' verdict that still lists unsupported statements is treated as unsupported.
    return {"supported": data["supported"] and not statements, "unsupported_statements": statements}

# ======================================================================
# Notebook 06, cell 38: citation validation
# ======================================================================
REFERENCE_PATTERN = re.compile(r"(?<!\d)(?<!\d\.)(\d{1,3})\s*[:：]\s*(\d{1,3})(?:\s*[-–]\s*(\d{1,3}))?(?!\d)(?!\.\d)")
ARABIC_MARK_PATTERN = re.compile(r"[ً-ْٰۖ-ۭٱ]")
QUOTED_SEGMENT_PATTERN = re.compile(r"[﴿«\"“]([^﴾»\"”]{3,})[﴾»\"”]")
NUMBER_PATTERN = re.compile(r"(?<![\w:])(\d+)(?![\w:])")

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
          "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_to_words(number):
    """English words for 0–999,999 (used to match numbers written as words in the translation)."""
    if number < 20:
        return _UNITS[number]
    if number < 100:
        return _TENS[number // 10] + ("" if number % 10 == 0 else "-" + _UNITS[number % 10])
    if number < 1000:
        rest = number % 100
        return _UNITS[number // 100] + " hundred" + ("" if rest == 0 else " and " + number_to_words(rest))
    if number < 1_000_000:
        rest = number % 1000
        return (number_to_words(number // 1000) + " thousand"
                + ("" if rest == 0 else (" and " if rest < 100 else " ") + number_to_words(rest)))
    return str(number)


def canonical_verse_id(reference):
    match = re.fullmatch(r"\s*(\d{1,3})\s*[:：]\s*(\d{1,3})\s*", str(reference).translate(ARABIC_INDIC_DIGITS))
    return f"{int(match.group(1))}:{int(match.group(2))}" if match else None


def extract_inline_references(text):
    """References written in the answer text, with ranges expanded (2:153-155 → 2:153, 2:154, 2:155)."""
    references = []
    for match in REFERENCE_PATTERN.finditer(str(text).translate(ARABIC_INDIC_DIGITS)):
        surah, start = int(match.group(1)), int(match.group(2))
        end = int(match.group(3)) if match.group(3) else start
        if end < start or end - start > 50:
            end = start
        references.extend(f"{surah}:{ayah}" for ayah in range(start, end + 1))
    return references


def find_reproduced_arabic_spans(answer):
    """Arabic passages that look like reproduced scripture: quoted segments or runs of diacritized words."""
    spans = []
    for match in QUOTED_SEGMENT_PATTERN.finditer(answer):
        segment = match.group(1)
        if len(ARABIC_LETTER_PATTERN.findall(segment)) >= 6:
            spans.append(segment.strip())
    run = []
    for token in answer.split() + [""]:
        if ARABIC_MARK_PATTERN.search(token):
            run.append(token)
        else:
            if len(run) >= 3:
                spans.append(" ".join(run))
            run = []
    return spans


def is_verbatim_fragment(span, normalized_verses):
    normalized_span = normalize_for_matching(span)
    if len(normalized_span.split()) < 3:
        return True
    return any(f" {normalized_span} " in f" {verse} " for verse in normalized_verses)


def find_unsupported_numbers(answer, cited_evidence, question):
    text_without_references = REFERENCE_PATTERN.sub(" ", str(answer).translate(ARABIC_INDIC_DIGITS))
    support_text = " ".join(
        [str(question).translate(ARABIC_INDIC_DIGITS).lower()]
        + [item["english_text"].lower() for item in cited_evidence]
    )
    unsupported = []
    for value in NUMBER_PATTERN.findall(text_without_references):
        number = int(value)
        words = number_to_words(number)
        word_forms = {words, words.replace("-", " ")}
        if words.startswith("one "):                       # "a thousand", "a hundred"
            word_forms.add("a " + words[4:])
        if (re.search(rf"(?<!\d){number}(?!\d)", support_text)
                or any(re.search(rf"\b{re.escape(form)}\b", support_text) for form in word_forms)):
            continue
        unsupported.append(value)
    return unsupported


def validate_llm_output(llm_output, evidence, lookup, question=""):
    issues = []
    evidence_by_id = {item["verse_id"]: item for item in evidence}

    declared = []
    for reference in llm_output.get("cited_verse_ids", []):
        canonical = canonical_verse_id(reference)
        if canonical is None:
            issues.append({"type": "malformed_reference", "detail": str(reference)})
        else:
            declared.append(canonical)
    inline = extract_inline_references(llm_output.get("answer", ""))
    ordered_ids = list(dict.fromkeys(declared + inline))

    valid_ids = []
    for verse_id in ordered_ids:
        if verse_id not in lookup:
            issues.append({"type": "nonexistent_reference", "detail": f"{verse_id} is not a verse of the Quran dataset"})
        elif verse_id not in evidence_by_id:
            issues.append({"type": "unretrieved_reference", "detail": f"{verse_id} was not among the retrieved verses"})
        else:
            valid_ids.append(verse_id)

    if llm_output.get("status") == "answered" and not valid_ids:
        issues.append({"type": "missing_citation", "detail": "the answer cites no retrieved verse"})

    citations = []
    for verse_id in valid_ids:
        item, record = evidence_by_id[verse_id], lookup[verse_id]
        if (item["arabic_text"] != record["ar_display"] or item["english_text"] != record["en_sahih"]
                or item["index_original_text"] != record["ar_uthmani"]
                or (item["surah"], item["ayah"]) != (record["surah"], record["ayah"])):
            issues.append({"type": "text_mismatch", "detail": f"{verse_id}: index/display text differs from dataset"})
        citations.append({
            "verse_id": verse_id,
            "reference": f"Surah {record['surah']}, Ayah {record['ayah']}",
            "arabic_text": record["ar_display"],          # copied from the dataset, never from the LLM
            "english_text": record["en_sahih"],
            "similarity": item["similarity"],
        })

    normalized_verses = []
    for item in evidence:
        record = lookup[item["verse_id"]]
        normalized_verses += [normalize_for_matching(record["ar_display"]), normalize_for_matching(record["ar_search"])]
    notes = []
    for span in find_reproduced_arabic_spans(llm_output.get("answer", "")):
        if is_verbatim_fragment(span, normalized_verses):
            notes.append(f"verbatim verse fragment reproduced: {span[:60]}")
        else:
            issues.append({"type": "modified_verse_text", "detail": span[:120]})

    cited_evidence = [evidence_by_id[verse_id] for verse_id in valid_ids]
    for value in find_unsupported_numbers(llm_output.get("answer", ""), cited_evidence, question):
        issues.append({"type": "unsupported_number", "detail": f"'{value}' does not appear in the cited verses"})

    return {"is_valid": not issues, "issues": issues, "notes": notes,
            "declared_ids": declared, "inline_ids": inline, "citations": citations}


def build_evidence_from_ids(verse_ids, lookup, similarities=None):
    """Evidence records built directly from the dataset (used for offline validation tests)."""
    evidence = []
    for rank, verse_id in enumerate(verse_ids, start=1):
        record = lookup[verse_id]
        evidence.append({
            "rank": rank, "verse_id": verse_id, "surah": record["surah"], "ayah": record["ayah"],
            "similarity": (similarities or {}).get(verse_id, 0.0), "cosine_distance": None,
            "arabic_text": record["ar_display"], "english_text": record["en_sahih"],
            "index_original_text": record["ar_uthmani"],
        })
    return evidence
