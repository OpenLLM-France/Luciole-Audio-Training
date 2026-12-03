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
WEIGHTS = {"case": {"cased_punct": 0.8, "lower_punct": 0.05, "lower_nopunct": 0.05, "cased_nopunct": 0.05},
           "language_tags": {"switch": 0.5, "same": 0.1},
           "events": {"present": 0.7, "absent_line": 0.4, "absent_dataset": 0.01},
           "hesitations": {"present": 0.7, "absent_line": 0.4, "absent_dataset": 0.01},
           "words": {"present": 0.25, "absent_line": 0.25},
           "diarization": {"both": 0.25, "transcript": 0.5, "timestamps": 0.25},
           "language_name": 0.25}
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
            "language_tags": [True, False] if custom.get("inline_tags", True) else [False],
            "diarization": (["both", "transcript", "timestamps"] if custom.get("timestamps", True)
                            else ["transcript"]) if custom.get("diarization") else [None]}


def n_combinations(custom, formats=("digits",)):
    """How many combinations the line really varies in: events / hesitations when its dataset annotates
    them (not what is asked for at 1 % only), its cases, language tags, and the number format when the
    line is in both files (a line with no number too: it is right in both)."""
    f = feasible(custom)
    n = len(f["case"]) * len(f["language_tags"])
    n *= 2 if annotated(custom, "events") else 1
    n *= 2 if annotated(custom, "hesitations") else 1
    n *= len(formats)
    if custom.get("diarization"):        # without the transcript: neither case nor tags
        n = n * (len(f["diarization"]) - ("timestamps" in f["diarization"])) + ("timestamps" in f["diarization"])
    return n


def status(custom, text, axis):
    """present, absent_line or absent_dataset: what the line has of events, hesitations or words
    (numbers); switch or same for language_tags: the full text tags several languages or not."""
    if axis == "language_tags":
        return "switch" if len({t.strip() for t in TAG_LANG_RE.findall(text)}) > 1 else "same"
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
    diar_total = sum(weights["diarization"][d] for d in f["diarization"] if d)
    out = []
    for e, h, case, tags, fmt, diar in itertools.product(f["events"], f["hesitations"], f["case"],
                                                         f["language_tags"], formats, f["diarization"]):
        if not available(custom, e, h):
            continue
        w = prob("events", e) * prob("hesitations", h) * prob("language_tags", tags) \
            * case_w[case] / case_total
        if len(formats) > 1:
            p = weights["words"][status(custom, text, "words")]
            w *= p if fmt == "words" else 1 - p
        combo = {"events": e, "hesitations": h, "case": case, "language_tags": tags, "numbers": fmt}
        if diar:
            if diar == "timestamps":         # no text: one combination, its case and tags unsaid
                if case != f["case"][0] or tags:
                    continue
                w = 1.0
            w *= weights["diarization"][diar] / diar_total
            combo["diarization"] = diar
        out.append((combo, w))
    return out


def default_combination(custom):
    """Every value by default (the case of the source when it has no other), or None when the
    output without markers dropped the line."""
    if not available(custom, False, False):
        return None
    f = feasible(custom)
    combo = {"events": False, "hesitations": False, "case": f["case"][0], "language_tags": False, "numbers": "digits"}
    if custom.get("diarization"):
        combo["diarization"] = f["diarization"][0]
    return combo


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


DIAR_OUT_RE = re.compile(r"^<S\d+>(?: \[(?P<start>\d+(?:\.\d+)?)\])?(?P<words> (?!\[\d).*?)?(?: \[\d+(?:\.\d+)?\])?$")
DIAR_TURN_RE = re.compile(r"^(<S\d+>) \[(\d+(?:\.\d+)?)\] (.*?) ?\[(\d+(?:\.\d+)?)\]$")


def render_text(out, custom, combo):
    """The case and punctuation of the combination on a text (no markup left)."""
    if combo["case"] in ("lower_nopunct", "cased_nopunct"):
        out = strip_punctuation(out)
    if combo["case"] in ("lower_punct", "lower_nopunct"):
        out = out.lower()
    return out


def render_diarization(text, custom, combo):
    """A full diarization text (a turn per line, "<S1> [0.00] <fr> text [1.20]") in the combination's
    format: both (that), transcript ("<S1> <fr> text"), timestamps ("<S1> [0.00] [1.20]")."""
    lines, pending = [], None                       # pending: the tag of a turn left out
    for line in text.split("\n"):
        m = DIAR_TURN_RE.match(line)
        if not m:
            raise ValueError(f"not a diarization turn: {line!r}")
        speaker, start, words, end = m.groups()
        if combo["diarization"] == "timestamps":
            lines.append(f"{speaker} [{start}] [{end}]")
            continue
        if not combo["language_tags"]:
            words = " ".join(TAG_LANG_RE.sub(" ", words).split())
        words = render_text(words, custom, combo).strip()
        if not WORD_CHAR_RE.search(TAG_LANG_RE.sub(" ", words)):
            tags = TAG_LANG_RE.findall(words)
            pending = tags[-1].strip() if tags else pending
            continue                                  # a turn left with nothing to write
        if pending and not words.startswith("<"):
            words = f"{pending} {words}"
        pending = None
        lines.append(f"{speaker} [{start}] {words} [{end}]" if combo["diarization"] == "both"
                     else f"{speaker} {words}")
    return "\n".join(lines)


def render(text, custom, combo):
    """The Assistant text of the combination (numbers: those of the file)."""
    if custom.get("diarization"):
        return render_diarization(text, custom, combo)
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
    if custom.get("diarization"):
        return diarization_prompt(rng, combo, custom)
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


def diarization_prompt(rng, combo, custom):
    """Task: diarize, Language (auto, or the target of a translation), Timestamps, Transcript, and
    the case and language tags of the transcript when there is one."""
    diar, uncased = combo["diarization"], text_language(custom) in UNCASED
    fields = [("Language", f"<{custom['target']}>" if custom.get("target") else "auto"),
              ("Timestamps", "no" if diar == "transcript" else "yes"),
              ("Transcript", "no" if diar == "timestamps" else "yes")]
    omit = ("Lowercase", "Punctuation", "Language tags") if diar == "timestamps" else \
        ("Lowercase",) if uncased else ()
    if diar != "timestamps":
        fields += [("Punctuation", "no" if combo["case"] == "cased_nopunct" else "yes")] if uncased else \
            kv_prompts.fields_of({"nocasepunc": NOCASEPUNC[combo["case"]]})
        fields += kv_prompts.fields_of({"language_tags": "yes" if combo["language_tags"] else "no"})
    return kv_prompts.compose(rng, "diarize", fields, omit=omit)


def check(text, combo, number_format, hesitation_words=(), number_analyse=None):
    """The constraints of the combination the rendered text breaks (empty: coherent).
    hesitation_words: the written hesitations of the language (euh, hmm); number_analyse: text ->
    (some number in digits, some in words), clean_asr.py NumberFormat.analyse."""
    bad = []
    if "diarization" in combo:
        turns = [DIAR_OUT_RE.match(line) for line in text.split("\n")]
        if not text or any(t is None for t in turns):
            return ["diarization format"]
        words = [t["words"] or "" for t in turns]
        if any(bool(t["start"]) != (combo["diarization"] != "transcript") for t in turns) or \
                any(bool(w.strip()) != (combo["diarization"] != "timestamps") for w in words):
            bad.append("diarization format")
        text = " ".join(words)
        if combo["diarization"] == "timestamps":
            return bad
        combo = {**combo, "events": True, "hesitations": True}       # neither is a constraint here
        hesitation_words, number_analyse = (), None
        if bool(TAG_LANG_RE.search(text)) != combo["language_tags"]:
            bad.append("language_tags")
        text = " ".join(TAG_LANG_RE.sub(" ", text).split())
        combo["language_tags"] = False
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
