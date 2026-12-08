"""Render a line of formatted/<Dataset>/full/ for one combination of the prompt settings of the
transcribe SALM (transcribe_prompt.py / transcribe_prompt.json).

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
(the marker outputs whose text is empty: nothing to transcribe, empty_keys()); a diarization line
(diarization: true) has a turn per line, "<S1> [0.00] <fr> text [1.20]" (a language tag at least at
each language change), timestamps (false: the transcript only) and transcript (false: no words, the
timestamps only, VoxCeleb). A code-switching text has a tag at each language change (inline_tags).
render() and draw() also read custom["duration"] (the audio's, s), set by the caller.

A combination: events, hesitations (bool), case (cased_punct, lower_punct, lower_nopunct,
cased_nopunct), language_tags (bool), numbers (the file's), text, speakers, timestamps (bool: the
layout), source (None: <auto>, else the candidate languages, drawn by draw_source()). render()
writes the output (a line per segment, transcribe_prompt.format_line), prompt() its prompt, check()
what the output breaks of it.

    from kv_render import draw, render, prompt, check
"""
import fnmatch
import itertools
import os
import re

import yaml

import transcribe_prompt as TP

MARK_RE = re.compile(r"\{(eh|e|h):([^{}]*)\}")
TAG_RE = re.compile(r"\[[^\[\]]+\]")
TAG_LANG_RE = re.compile(r"<[a-z]{2,3}> ?")
SPLIT_LANG_RE = re.compile(r"<([a-z]{2,3})> ?")
WORD_CHAR_RE = re.compile(r"[^\W_]")
PUNCT_RE = re.compile(r"[.,;:!?…،؛؟]")
# removed for no punctuation: but inside a token (3.5, 12:30, example.com); apostrophes and in-word hyphens stay
NOPUNCT_RE = re.compile(r"[?!…¿¡،؛؟«»“”„\"()]|[.,;:]+(?=\s|$)|(?:^|(?<=\s))[.,;:]+|(?:^|(?<=\s))[-–—](?=\s|$)")
CASES = ("cased_punct", "lower_punct", "lower_nopunct", "cased_nopunct")
# the cases a line can be rendered in, from its source case
CASES_OF = {"cased_punct": CASES, "lower_punct": ("lower_punct", "lower_nopunct"), "lower_nopunct": ("lower_nopunct",)}
# the languages a superset source list draws its extra candidates from
LANGUAGES = ("fr", "en", "es", "it", "nl", "de", "pt", "ar")
# The draw probabilities, to tune. events / hesitations / words: how often the value that is not the
# default is asked for (Events / Disfluencies: on, Digits: off), by what the line has (status()):
# present, absent_line (the dataset annotates it, not in this line: asking for it teaches the model
# not to make it up), absent_dataset (never annotated, read speech).
WEIGHTS = {"case": {"cased_punct": 0.8, "lower_punct": 0.07, "lower_nopunct": 0.06, "cased_nopunct": 0.02},
           # language tags asked for, by the languages of the full text: several, or one
           "language_tags": {"switch": 0.5, "same": 0.1},
           "events": {"present": 0.7, "absent_line": 0.4, "absent_dataset": 0.01},
           "hesitations": {"present": 0.7, "absent_line": 0.4, "absent_dataset": 0.01},
           "words": {"present": 0.25, "absent_line": 0.25},
           # what a line writes, "+"-joined (text, speakers, timestamps; no "text": <no_text>).
           # diarization: a diarization line (without its transcript, VoxCeleb: the layouts with no
           # text, their weights renormalized); asr: a line of ASR_TIMESTAMPS; asr_speakers(_timestamps):
           # a line of ASR_SPEAKERS (one speaker per clip: <S1>), not of / of ASR_TIMESTAMPS; others: text
           # only (how many speak in an ASR clip is not known)
           "layout": {"diarization": {"text+speakers+timestamps": 0.25, "text+speakers": 0.30,
                                      "text+timestamps": 0.05, "text": 0.05,
                                      "speakers+timestamps": 0.25, "timestamps": 0.10},
                      "asr": {"text": 0.8, "text+timestamps": 0.2},
                      "asr_speakers": {"text": 0.8, "text+speakers": 0.2},
                      "asr_speakers_timestamps": {"text": 0.6, "text+speakers": 0.15, "text+timestamps": 0.15,
                                                  "text+speakers+timestamps": 0.1},
                      # a diarization line rendered as ASR (custom.layout_profile asr: CVCodeSwitching*)
                      "asr_turns": {"text": 0.85, "text+timestamps": 0.15}},
           # the <source> line: auto, the languages of the audio (exact), or them and others
           # (superset, so that a list does not mean that all its languages are spoken); mono: one
           # language in the audio, multi: code-switching
           "source": {"mono": {"auto": 0.4, "exact": 0.4, "superset": 0.2},
                      "multi": {"auto": 0.4, "exact": 0.4, "superset": 0.2}},
           # how many languages (of LANGUAGES) a superset list adds
           "source_extra": {1: 0.3, 2: 0.3, 3: 0.3, 4: 0.1}}
# the per-file WEIGHTS (render_formatted.py --weights): see the file
WEIGHT_OVERRIDES_PATH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "processing",
                                     "clean_asr", "conf", "render_weights.yaml"))


def load_overrides(path=WEIGHT_OVERRIDES_PATH):
    """[(patterns, {axis: weights})] of a render_weights.yaml, checked against WEIGHTS."""
    with open(path, encoding="utf-8") as f:
        entries = (yaml.safe_load(f) or {}).get("overrides") or []
    out = []
    for entry in entries:
        entry = dict(entry)
        patterns = entry.pop("match")
        patterns = [patterns] if isinstance(patterns, str) else list(patterns)
        for axis, w in entry.items():
            if axis not in WEIGHTS:
                raise ValueError(f"{path}: unknown axis {axis!r} (WEIGHTS: {sorted(WEIGHTS)})")
            if isinstance(WEIGHTS[axis], dict) and set(w) - set(WEIGHTS[axis]):
                raise ValueError(f"{path}: {axis} values {sorted(set(w) - set(WEIGHTS[axis]))} not in WEIGHTS")
        out.append((patterns, entry))
    return out


def weights_for(name, overrides=()):
    """WEIGHTS with the overrides (load_overrides) whose patterns match name
    ("<language>/<Dataset>/<file name>"), in order (the last match wins)."""
    out = dict(WEIGHTS)
    for patterns, axes in overrides:
        if any(fnmatch.fnmatch(name, p) for p in patterns):
            out.update(axes)
    return out
# "<language>/<dataset_name>" of the ASR datasets whose audio starts with the speech (no leading
# silence): their lines may be rendered with timestamps, [0.0] text [duration] (a mixed nonspeech
# line: a turn per region of its clip, custom.nonspeech_spans). Measured 2026-12-04
# on 20 clips each (energy > max - 30 dB): leading silence p90 <= 0.06 s, trailing median <= 0.03 s
# (CommonVoice, FLEURS, MLS, Speech-MASSIVE: 0.4-1 s, out)
ASR_TIMESTAMPS = {f"{l}/Multilingual_TEDx" for l in ("fr", "de", "es", "it", "pt", "ar")} | {
    "fr/CFPP2000", "fr/CLAPI", "fr/OFROM", "fr/SUMM-RE", "fr/CFPB", "fr/ESLO", "fr/YouTubeFr",
    "en/PeoplesSpeech", "ar/MGB5"}
# the ASR / AST datasets (custom.dataset_name, "<pair>/" of a translation dropped) of one speaker
# per clip, its nonspeech lines included (build_nonspeech.py joins consecutive segments of one
# recording): their lines may be rendered with <speakers>, <S1>
ASR_SPEAKERS = ("CommonVoice*", "CoVoST", "FLEURS", "FLEURS_nonspeech", "Multilingual_LibriSpeech*", "Multilingual_TEDx")


def one_speaker(custom):
    name = (custom.get("dataset_name") or "").split("/")[-1]
    return not custom.get("diarization") and any(fnmatch.fnmatch(name, p) for p in ASR_SPEAKERS)


# languages with no case: the case axis is the punctuation only (cased_punct / cased_nopunct, each
# with the weight of its lowercase twin added), always <no_lowercase>
UNCASED = {"ar"}
EH_SIDE = {(True, True): 0, (True, False): 1, (False, True): 2, (False, False): 3}
DIAR_TURN_RE = re.compile(r"^<S(\d+)> \[(\d+(?:\.\d+)?)\] (.*?) ?\[(\d+(?:\.\d+)?)\]$")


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


def language_known(custom):
    """The languages of the audio, [] when unknown (mul without a list: VoxCeleb)."""
    if custom.get("languages"):
        return list(custom["languages"])
    return [] if custom.get("language") in (None, "mul") else [custom["language"]]


BG_TYPES = ("silence", "noise", "music")


def nonspeech_turns(text, spans):
    """[(start, end, full text)] of a mixed nonspeech line, a turn per region of its clip (spans:
    custom.nonspeech_spans; a background region: its tag alone, {e:[music]|}), or None when the
    tags of the text are not those of the regions, in order (a [music] of the speech itself)."""
    if not spans:
        return None
    items = []                                   # strings: a {..} group or a plain word
    pos = 0
    for m in MARK_RE.finditer(text):
        items += text[pos:m.start()].split()
        kind, parts = m[1], m[2].split("|")
        sides = [0] if kind == "e" else [0, 1] if kind == "eh" else []
        others = [j for j in range(len(parts)) if j not in sides]
        moved = False
        for t in BG_TYPES:
            tag = f"[{t}]"
            if not sides or any(tag in parts[j] for j in others):
                continue
            if m[0] == f"{{e:{tag}|}}":
                break                            # the tag alone already
            rest = None
            if all(parts[j].rstrip().endswith(tag) for j in sides):
                for j in sides:
                    parts[j] = parts[j].rstrip()[: -len(tag)].rstrip()
                rest, after = f"{{{kind}:{'|'.join(parts)}}}", True
            elif all(parts[j].lstrip().startswith(tag) for j in sides):
                for j in sides:
                    parts[j] = parts[j].lstrip()[len(tag):].lstrip()
                rest, after = f"{{{kind}:{'|'.join(parts)}}}", False
            if rest is not None:
                rest = [rest] if any(parts) else []
                items += rest + [f"{{e:{tag}|}}"] if after else [f"{{e:{tag}|}}"] + rest
                moved = True
            if moved:
                break
        if not moved:
            items.append(m[0])
        pos = m.end()
    items += text[pos:].split()

    def bg(x):
        for t in BG_TYPES:
            if x in (f"[{t}]", f"{{e:[{t}]|}}"):
                return t
        return None
    tags = [i for i, x in enumerate(items) if bg(x)]
    if [bg(items[i]) for i in tags] != [r for r, _, _ in spans if r != "speech"]:
        return None
    out, prev, k = [], 0, 0
    for region, start, end in spans:
        if region == "speech":
            nxt = tags[k] if k < len(tags) else len(items)
            chunk = " ".join(items[prev:nxt])
            if not chunk:
                return None
            out.append((start, end, chunk))
            prev = nxt
        else:
            if items[prev:tags[k]]:
                return None                      # words before a background that follows no speech
            out.append((start, end, items[tags[k]]))
            prev = tags[k] + 1
            k += 1
    return out if not items[prev:] else None


def segments(text, custom):
    """[{lang, speaker, start, end, text}] of a full text (None: unknown); a language tag splits a
    turn, its inner bounds unknown. The language of a span: its tag, else the one before, else the
    line's."""
    langs = language_known(custom)
    last = langs[0] if len(langs) == 1 else None
    if custom.get("diarization"):
        turns = []
        for line in text.split("\n"):
            m = DIAR_TURN_RE.match(line)
            if not m:
                raise ValueError(f"not a diarization turn: {line!r}")
            turns.append((int(m[1]), float(m[2]), float(m[4]), m[3]))
    elif nonspeech_turns(text, custom.get("nonspeech_spans")):
        speaker = 1 if one_speaker(custom) else None
        turns = [(speaker, a, b, t) for a, b, t in nonspeech_turns(text, custom["nonspeech_spans"])]
    else:
        duration = custom.get("duration")
        turns = [(1 if one_speaker(custom) else None, 0.0, duration, text)]
    out = []
    for speaker, start, end, words in turns:
        parts = SPLIT_LANG_RE.split(words)           # text, tag, text, tag, text...
        spans = [(None, parts[0])] + list(zip(parts[1::2], parts[2::2]))
        spans = [(lang, " ".join(t.split())) for lang, t in spans]
        spans = [x for i, x in enumerate(spans) if x[1] or (i == len(spans) - 1 and len(spans) == 1)]
        for i, (lang, t) in enumerate(spans):
            last = lang or last
            out.append({"lang": last, "speaker": speaker, "start": start if i == 0 else None,
                        "end": end if i == len(spans) - 1 else None, "text": t})
    return out


def layouts(custom, text, weights=WEIGHTS):
    """{layout: weight} of the line (layout: the "+"-joined text, speakers, timestamps it writes)."""
    w = weights["layout"]
    if custom.get("diarization"):
        profile = "asr_turns" if custom.get("layout_profile") == "asr" else "diarization"
        out = {k: v for k, v in w[profile].items()
               if ("text" in k.split("+")) == custom.get("transcript", True) or
               (custom.get("transcript", True) and "text" not in k.split("+"))}
        if not custom.get("timestamps", True):
            out = {k: v for k, v in out.items() if "timestamps" not in k.split("+")}
        return out
    langs = len({t.strip() for t in TAG_LANG_RE.findall(text)})
    if "nonspeech_spans" in custom and not nonspeech_turns(text, custom["nonspeech_spans"]):
        return {"text": 1.0}                     # a mixed clip whose speech is not located
    timestamps = f"{custom.get('language')}/{custom.get('dataset_name')}" in ASR_TIMESTAMPS and \
        custom.get("duration") and langs <= 1
    if one_speaker(custom) and has_words(strip_markup(text, False, False)):
        out = dict(w["asr_speakers_timestamps" if timestamps else "asr_speakers"])
        if custom.get("nonspeech_spans") and any(r != "speech" for r, _, _ in custom["nonspeech_spans"]):
            out.pop("text+speakers+timestamps", None)   # a background region is no speaker's turn
        return out
    return dict(w["asr"]) if timestamps else {"text": 1.0}


def flags(layout):
    parts = layout.split("+")
    return {"text": "text" in parts, "speakers": "speakers" in parts, "timestamps": "timestamps" in parts}


def feasible(custom, text=""):
    """{axis: values} the line can be rendered with."""
    cases = list(CASES_OF[custom.get("case", "cased_punct")])
    if text_language(custom) in UNCASED:
        cases = ["cased_punct", "cased_nopunct"] if "cased_punct" in cases else ["cased_nopunct"]
    tags = custom.get("inline_tags", True) and bool(language_known(custom))
    return {"events": [True, False] if custom.get("events") else [False],
            "hesitations": [True, False] if custom.get("hesitations") else [False],
            "case": cases,
            "language_tags": [True, False] if tags else [False],
            "layout": list(layouts(custom, text))}


def inner_switch(custom, text):
    """A turn of the full text changes language inside (its inner bounds unknown)."""
    return any(s["start"] is None or s["end"] is None for s in segments(text, custom)
               if s["text"] or not custom.get("transcript", True))


def n_combinations(custom, formats=("digits",), text=""):
    """How many combinations the line really varies in: events / hesitations when its dataset annotates
    them (not what is asked for at 1 % only), its cases, language tags, layouts, and the number
    format when the line is in both files (a line with no number too: it is right in both)."""
    f = feasible(custom, text)
    n = len(f["case"]) * len(f["language_tags"])
    n *= 2 if annotated(custom, "events") else 1
    n *= 2 if annotated(custom, "hesitations") else 1
    n *= len(formats)
    with_text = sum(flags(l)["text"] for l in f["layout"])
    return n * with_text + (len(f["layout"]) - with_text) * len(f["language_tags"])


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
    product of the weights of its values per axis. A layout with no text has one combination per
    language tags value (case, events, hesitations, numbers unsaid)."""
    f = feasible(custom, text)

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
    layout_w = layouts(custom, text, weights)
    layout_total = sum(layout_w.values())
    switch = inner_switch(custom, text)
    out = []
    for e, h, case, tags, fmt, layout in itertools.product(f["events"], f["hesitations"], f["case"],
                                                           f["language_tags"], formats, f["layout"]):
        fl = flags(layout)
        if fl["timestamps"] and tags and switch:     # a line at each language change: no time for it
            continue
        if not fl["text"]:
            if e or h or case != f["case"][0] or fmt != formats[0]:
                continue
            w = prob("language_tags", tags)
        else:
            if not available(custom, e, h):
                continue
            w = prob("events", e) * prob("hesitations", h) * prob("language_tags", tags) \
                * case_w[case] / case_total
            if len(formats) > 1:
                p = weights["words"][status(custom, text, "words")]
                w *= p if fmt == "words" else 1 - p
        w *= layout_w[layout] / layout_total
        out.append(({"events": e, "hesitations": h, "case": case, "language_tags": tags, "numbers": fmt,
                     **fl}, w))
    return out


def default_combination(custom, text=""):
    """Every value by default (the case of the source when it has no other; a diarization line: its
    first layout, all it can say; <source><auto>), or None when the output without markers dropped the line."""
    if not available(custom, False, False):
        return None
    f = feasible(custom, text)
    switch = inner_switch(custom, text)
    layout = next((l for l in f["layout"] if not (flags(l)["timestamps"] and switch)), None) \
        if custom.get("diarization") else "text"
    if layout is None:
        return None
    return {"events": False, "hesitations": False, "case": f["case"][0], "language_tags": False,
            "numbers": "digits", **flags(layout), "source": None}


def draw(rng, custom, text, k=1, formats=("digits",), weights=WEIGHTS):
    """k distinct combinations the line allows (fewer when it has fewer), drawn one by one without
    replacement from its pool() with the weights."""
    items = [x for x in pool(custom, text, formats, weights) if x[1] > 0]
    out = []
    while items and len(out) < k:
        i = rng.choices(range(len(items)), weights=[w for _, w in items])[0]
        out.append(items.pop(i)[0])
    return out


def choice(rng, weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def draw_source(rng, custom, weights=WEIGHTS):
    """The candidate languages of the <source> line (None: <auto>), in random order: the languages
    of the audio, with extra ones from LANGUAGES for a superset (never the target)."""
    langs = language_known(custom)
    if not langs:
        return None
    kind = choice(rng, weights["source"]["multi" if len(langs) > 1 else "mono"])
    if kind == "auto":
        return None
    if kind == "superset":
        others = [l for l in LANGUAGES if l not in langs and l != custom.get("target")]
        langs = langs + rng.sample(others, min(choice(rng, weights["source_extra"]), len(others)))
    rng.shuffle(langs)
    return langs


def strip_punctuation(text):
    """The punctuation removed (NOPUNCT_RE), again while a removal uncovers more ("seq.)." -> "seq")."""
    while True:
        out = " ".join(NOPUNCT_RE.sub(" ", text).split())
        if out == text:
            return out
        text = out


def render_text(out, custom, combo):
    """The case and punctuation of the combination on a text (no markup left)."""
    if combo["case"] in ("lower_nopunct", "cased_nopunct"):
        out = strip_punctuation(out)
    if combo["case"] in ("lower_punct", "lower_nopunct"):
        out = out.lower()
    return out


def has_words(text):
    return bool(WORD_CHAR_RE.search(TAG_RE.sub(" ", text)))


def render(text, custom, combo):
    """The Assistant text of the combination (numbers: those of the file): a line per segment
    (transcribe_prompt.format_line), consecutive segments merged while neither the speaker (asked
    for or not) nor, with language tags, the language changes; every segment its own line with
    timestamps."""
    lines = []
    for seg in segments(text, custom):
        words = None
        if combo["text"]:
            words = render_text(strip_markup(seg["text"], combo["events"], combo["hesitations"]), custom, combo)
            if is_empty(words, combo["events"]):
                continue                             # nothing to write in this segment
        lang = seg["lang"] if combo["language_tags"] and (words is None or has_words(words)) else None
        if combo["language_tags"] and lang is None and words is None:
            raise ValueError("no language for a tag")
        # a new line at each change of speaker (written or not) or, with tags, of language
        key = (seg["speaker"], seg["lang"] if combo["language_tags"] else None)
        if lines and not combo["timestamps"] and lines[-1]["key"] == key:
            last = lines[-1]
            last["text"] = " ".join(x for x in (last["text"], words) if x) or None
            last["lang"] = last["lang"] or lang
            continue
        if combo["timestamps"] and (seg["start"] is None or seg["end"] is None):
            raise ValueError("a segment with no time")
        lines.append({"key": key, "lang": lang, "speaker": seg["speaker"] if combo["speakers"] else None, "text": words,
                      "start": seg["start"] if combo["timestamps"] else None,
                      "end": seg["end"] if combo["timestamps"] else None})
    if combo["timestamps"]:
        lines.sort(key=lambda l: l["start"])
    return "\n".join(TP.format_line(l["lang"], l["speaker"], l["start"], l["end"], l["text"]) for l in lines)


def prompt(rng, combo, number_format, custom=None, out_text=None):
    """The prompt of the combination; number_format: digits or words (the file's). A line with a
    `target` is a translation (<target><xx>); the source drawn when the combination has none. A
    verbatim transcript (custom.verbatim: the diarization corpora, hesitations kept) states
    <disfluencies>; a diarization line with no number conversion (no custom.converted) states
    <digits> when the output (out_text) has some, else <no_digits>. No text: the style by default."""
    custom = custom or {}
    source = combo["source"] if "source" in combo else draw_source(rng, custom)
    settings = {"source": source, "target": custom.get("target"), "text": combo["text"],
                "language_tags": combo["language_tags"], "speakers": combo["speakers"],
                "timestamps": combo["timestamps"]}
    if combo["text"]:
        diar = bool(custom.get("diarization"))
        settings.update(
            lowercase=combo["case"] in ("lower_punct", "lower_nopunct") and text_language(custom) not in UNCASED,
            punctuation=combo["case"] in ("cased_punct", "lower_punct"),
            events=combo["events"],
            disfluencies=combo["hesitations"] or bool(custom.get("verbatim")),
            digits=number_format == "digits" if not (diar and "converted" not in custom and out_text is not None)
            else any(re.search(r"\d", l["text"] or "") for l in TP.parse_output(out_text)))
    return TP.compose(settings)


def check(text, combo, number_format, hesitation_words=(), number_analyse=None, diarization=False):
    """The constraints of the combination the rendered text breaks (empty: coherent).
    hesitation_words: the written hesitations of the language (euh, hmm); number_analyse: text ->
    (some number in digits, some in words), clean_asr.py NumberFormat.analyse. diarization: neither
    events nor hesitations are constraints (kept as transcribed), an empty output is wrong."""
    if text == "":
        return ["empty"] if diarization or not combo["text"] else []
    bad = set()
    lines = TP.parse_output(text)
    for l in lines:
        if (l["speaker"] is not None) != combo["speakers"]:
            bad.add("speakers")
        if (l["start"] is not None) != combo["timestamps"] or (l["end"] is not None) != combo["timestamps"]:
            bad.add("timestamps")
        if bool(l["text"]) != combo["text"]:
            bad.add("text")
        if TAG_LANG_RE.search(l["text"] or "") or "<S" in (l["text"] or ""):
            bad.add("language_tags")
        wants_tag = combo["language_tags"] and (not combo["text"] or has_words(l["text"] or ""))
        if (l["lang"] is not None) != wants_tag:
            bad.add("language_tags")
    if not combo["text"]:
        return sorted(bad)
    if diarization:
        combo = {**combo, "events": True, "hesitations": True}
        hesitation_words, number_analyse = (), None
    body = " ".join(l["text"] for l in lines if l["text"])
    plain = TAG_RE.sub(" ", body)
    if combo["case"] in ("lower_punct", "lower_nopunct") and any(c.isupper() for c in plain):
        bad.add("uppercase")
    if combo["case"] in ("lower_nopunct", "cased_nopunct") and NOPUNCT_RE.search(plain):
        bad.add("punctuation")
    if not combo["events"] and TAG_RE.search(body):
        bad.add("events")
    if not combo["hesitations"] and hesitation_words:
        words = {w.strip(".,;:!?…").lower() for w in plain.split()}
        if words & set(hesitation_words):
            bad.add("hesitations")
    if number_analyse is not None:
        digits, words = number_analyse(body)
        if (number_format == "digits" and words) or (number_format == "words" and digits):
            bad.add("numbers")
    return sorted(bad)
