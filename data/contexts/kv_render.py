"""Render a line of formatted/<Dataset>/full/ for one combination of the key-value constraints.

A full line (build_formatted.py) has every marker its dataset annotates, as alternatives taken from
the real outputs of clean_asr.py, in its Assistant text:
  {h:<with hesitations>|<without>}         a span that only the hesitations change
  {e:<with events>|<without>}              a span that only the event [tags] change
  {eh:<both>|<events>|<hesitations>|<none>}  a span that both change
and its numbers in one format (full/*_digits.jsonl: in digits, full/*_words.jsonl: in words). Its
`custom`: dataset_name, language, events / hesitations ("annotated": the dataset has the filter,
the line may have some; "absent": no filter, asking for them is true but gets nothing, read speech;
false: never asked for), case
(cased_punct, lower_punct: lowercase with punctuation, lower_nopunct: neither, written lowercase),
numbers (none, digits, words: as in the source), converted (numbers converted from the source),
unavailable (the marker outputs clean_asr.py dropped the line from: "e", "h", "eh", ""), empty
(the marker outputs whose text is empty: nothing to transcribe, empty_keys()).

A combination: events, hesitations (bool), case (cased_punct, lower_punct, lower_nopunct,
cased_nopunct), language_tags (bool); the number format is the file's. render() writes the text,
prompt() its key-value prompt (kv_prompts.py: an absent key means its default, every constraint
is stated), check() what the text breaks of it.

    from kv_render import draw, render, prompt, check
"""
import re

import kv_prompts

MARK_RE = re.compile(r"\{(eh|e|h):([^{}]*)\}")
TAG_RE = re.compile(r"\[[^\[\]]+\]")
TAG_LANG_RE = re.compile(r"<[a-z]{2,3}> ?")
WORD_CHAR_RE = re.compile(r"[^\W_]")
PUNCT_RE = re.compile(r"[.,;:!?…،؛؟]")
# removed for no punctuation: but inside a token (3.5, 12:30, example.com); apostrophes and in-word hyphens stay
NOPUNCT_RE = re.compile(r"[?!…¿¡،؛؟«»“”„\"()]|[.,;:]+(?=\s|$)|(?:^|(?<=\s))[.,;:]+|(?:^|(?<=\s))[-–—](?=\s|$)")
CASES = ("cased_punct", "lower_punct", "lower_nopunct", "cased_nopunct")
NOCASEPUNC = {"cased_punct": "no", "lower_nopunct": "yes", "lower_punct": "lowercase", "cased_nopunct": "nopunct"}
# the cases a line can be rendered in, from its source case
CASES_OF = {"cased_punct": CASES, "lower_punct": ("lower_punct", "lower_nopunct"), "lower_nopunct": ("lower_nopunct",)}
# how often the value that is not the default is asked for (Events / Hesitations: yes, Digits: no),
# by what the line has (status()): present, absent_line (the dataset annotates it, not in this line:
# asking for it teaches the model not to make it up), absent_dataset (never annotated, read speech)
WEIGHTS = {"case": {"cased_punct": 0.6, "lower_punct": 0.1, "lower_nopunct": 0.1, "cased_nopunct": 0.1},
           "language_tags": 0.2,
           "events": {"present": 0.66, "absent_line": 0.33, "absent_dataset": 0.01},
           "hesitations": {"present": 0.66, "absent_line": 0.33, "absent_dataset": 0.01},
           "words": {"present": 0.33, "absent_line": 0.2}}
# languages with no case: the case axis is the punctuation only (cased_punct / cased_nopunct, each
# with the weight of its lowercase twin added), no Lowercase line in the prompts
UNCASED = {"ar"}
# how often a translation prompt names the source language: compose_ast_prompts.py MENTION, the
# share of source_target among the mentions that name the target
SOURCE_SHOWN = 0.30 / (0.55 + 0.30)
EH_SIDE = {(True, True): 0, (True, False): 1, (False, True): 2, (False, False): 3}


def strip_markup(text, events, hesitations):
    """The text of the clean_asr.py output that keeps these markers."""
    def side(m):
        kind, parts = m[1], m[2].split("|")
        if kind == "eh":
            return parts[EH_SIDE[(events, hesitations)]]
        return parts[0 if (events if kind == "e" else hesitations) else 1]
    return " ".join(MARK_RE.sub(side, text).split())


MARKER_KEYS = {(False, False): "", (True, False): "e", (False, True): "h", (True, True): "eh"}


def is_empty(text, events):
    """Nothing to transcribe: no letter nor digit but in [tags], and no [tag] kept."""
    return not WORD_CHAR_RE.search(TAG_RE.sub(" ", text)) and not (events and TAG_RE.search(text))


def empty_keys(text, unavailable=()):
    """The marker outputs ("", "e", "h", "eh") a full text is empty in."""
    return [k for (e, h), k in MARKER_KEYS.items()
            if k not in unavailable and is_empty(TAG_LANG_RE.sub(" ", strip_markup(text, e, h)), e)]


def annotated(custom, marker):
    return custom.get(marker) in ("annotated", True)


def available(custom, events, hesitations):
    """False when clean_asr.py dropped the line from the output keeping these markers (an absent
    marker keeps the text of the output without it)."""
    events, hesitations = events and annotated(custom, "events"), hesitations and annotated(custom, "hesitations")
    key = ("e" if events else "") + ("h" if hesitations else "")
    return key not in custom.get("unavailable", ())


def text_language(custom):
    """The language of the Assistant text: the target of a translation, else the audio's."""
    return custom.get("target") or custom.get("language")


def feasible(custom):
    """{axis: values} the line can be rendered with."""
    cases = list(CASES_OF[custom.get("case", "cased_punct")])
    if text_language(custom) in UNCASED:
        cases = ["cased_punct", "cased_nopunct"] if "cased_punct" in cases else ["cased_nopunct"]
    return {"events": [True, False] if custom.get("events") else [False],
            "hesitations": [True, False] if custom.get("hesitations") else [False],
            "case": cases,
            "language_tags": [True, False] if custom.get("inline_tags", True) else [False]}


def n_combinations(custom, formats=("digits",)):
    """How many combinations the line really varies in: events / hesitations when its dataset annotates
    them (not what is asked for at 1 % only), its cases, language tags, and the number format when the
    line is in both files (a line with no number too: it is right in both)."""
    f = feasible(custom)
    n = len(f["case"]) * len(f["language_tags"])
    n *= 2 if annotated(custom, "events") else 1
    n *= 2 if annotated(custom, "hesitations") else 1
    n *= len(formats)
    return n


def status(custom, text, axis):
    """present, absent_line or absent_dataset: what the line has of events, hesitations or words
    (numbers)."""
    if axis == "words":
        return "absent_line" if custom.get("numbers", "none") == "none" else "present"
    if not annotated(custom, axis):
        return "absent_dataset"
    kinds = ("e", "eh") if axis == "events" else ("h", "eh")
    return "present" if any(m[1] in kinds for m in MARK_RE.finditer(text)) else "absent_line"


def pool(custom, text, formats=("digits",), weights=WEIGHTS):
    """[(combination, weight)] of every combination the line allows (number format among `formats`,
    the files the line is in; a marker output clean_asr.py dropped the line from excluded): the
    product of the weights of its values per axis."""
    import itertools
    f = feasible(custom)

    def prob(axis, value):
        if len(f[axis]) == 1:
            return 1.0
        w = weights[axis]
        p = w[status(custom, text, axis)] if isinstance(w, dict) else w
        return p if value else 1 - p
    case_w = dict(weights["case"])
    if text_language(custom) in UNCASED:
        case_w = {"cased_punct": case_w["cased_punct"] + case_w["lower_punct"],
                  "cased_nopunct": case_w["cased_nopunct"] + case_w["lower_nopunct"]}
    case_total = sum(case_w[c] for c in f["case"])
    out = []
    for e, h, case, tags, fmt in itertools.product(f["events"], f["hesitations"], f["case"],
                                                   f["language_tags"], formats):
        if not available(custom, e, h):
            continue
        w = prob("events", e) * prob("hesitations", h) * prob("language_tags", tags) \
            * case_w[case] / case_total
        if len(formats) > 1:
            p = weights["words"][status(custom, text, "words")]
            w *= p if fmt == "words" else 1 - p
        out.append(({"events": e, "hesitations": h, "case": case, "language_tags": tags, "numbers": fmt}, w))
    return out


def default_combination(custom):
    """Every value by default (the case of the source when it has no other), or None when the
    output without markers dropped the line."""
    if not available(custom, False, False):
        return None
    return {"events": False, "hesitations": False, "case": feasible(custom)["case"][0],
            "language_tags": False, "numbers": "digits"}


def draw(rng, custom, text, k=1, formats=("digits",), weights=WEIGHTS):
    """k distinct combinations the line allows (fewer when it has fewer), drawn one by one without
    replacement from its pool() with the weights."""
    items = [x for x in pool(custom, text, formats, weights) if x[1] > 0]
    out = []
    while items and len(out) < k:
        i = rng.choices(range(len(items)), weights=[w for _, w in items])[0]
        out.append(items.pop(i)[0])
    return out


def strip_punctuation(text):
    """The punctuation removed (NOPUNCT_RE), again while a removal uncovers more ("seq.)." -> "seq")."""
    while True:
        out = " ".join(NOPUNCT_RE.sub(" ", text).split())
        if out == text:
            return out
        text = out


def render(text, custom, combo):
    """The Assistant text of the combination (numbers: those of the file)."""
    out = strip_markup(text, combo["events"], combo["hesitations"])
    if is_empty(TAG_LANG_RE.sub(" ", out), combo["events"]):
        return ""                                    # nothing to transcribe
    if combo["case"] in ("lower_nopunct", "cased_nopunct"):
        out = strip_punctuation(out)
    if combo["case"] in ("lower_punct", "lower_nopunct"):
        out = out.lower()
    if "inline_tags" in custom:                      # code-switching: a tag at each language change
        if not combo["language_tags"]:
            out = " ".join(TAG_LANG_RE.sub(" ", out).split())
    elif combo["language_tags"] and WORD_CHAR_RE.search(TAG_RE.sub(" ", out)):
        out = f"<{custom['language']}> {out}"
    return out


def prompt(rng, combo, number_format, custom=None):
    """The key-value prompt of the combination; number_format: digits or words (the file's). A line
    with a `target` is a translation (Task: translate, Language: <target>, Source language: <audio>
    SOURCE_SHOWN of the time); a text language with no case (UNCASED) gets no Lowercase line."""
    custom = custom or {}
    target, uncased = custom.get("target"), text_language(custom) in UNCASED
    fields = [("Punctuation", "no" if combo["case"] == "cased_nopunct" else "yes")] if uncased else \
        kv_prompts.fields_of({"nocasepunc": NOCASEPUNC[combo["case"]]})
    constraints = {"events": "yes" if combo["events"] else "no", "numbers": number_format,
                   "language_tags": "yes" if combo["language_tags"] else "no"}
    if target:
        fields = [("Language", f"<{target}>")] + fields
        if "languages" not in custom and rng.random() < SOURCE_SHOWN:   # code-switching: never one source
            fields.append(("Source language", f"<{custom['language']}>"))
    else:
        constraints.update({"disfluencies": "yes" if combo["hesitations"] else "no", "language": "source"})
    return kv_prompts.compose(rng, "translate" if target else "transcribe",
                              fields + kv_prompts.fields_of(constraints), omit=("Lowercase",) if uncased else ())


def check(text, combo, number_format, hesitation_words=(), number_analyse=None):
    """The constraints of the combination the rendered text breaks (empty: coherent).
    hesitation_words: the written hesitations of the language (euh, hmm); number_analyse: text ->
    (some number in digits, some in words), clean_asr.py NumberFormat.analyse."""
    bad = []
    body = " ".join(TAG_LANG_RE.sub(" ", text).split())
    plain = TAG_RE.sub(" ", body)
    if combo["case"] in ("lower_punct", "lower_nopunct") and any(c.isupper() for c in plain):
        bad.append("uppercase")
    if combo["case"] in ("lower_nopunct", "cased_nopunct") and NOPUNCT_RE.search(plain):
        bad.append("punctuation")
    if not combo["events"] and TAG_RE.search(body):
        bad.append("events")
    if not combo["hesitations"] and hesitation_words:
        words = {w.strip(".,;:!?…").lower() for w in plain.split()}
        if words & set(hesitation_words):
            bad.append("hesitations")
    if (text != body) != (combo["language_tags"] and bool(WORD_CHAR_RE.search(plain))):
        bad.append("language_tags")
    if number_analyse is not None:
        digits, words = number_analyse(body)
        if (number_format == "digits" and words) or (number_format == "words" and digits):
            bad.append("numbers")
    return bad
