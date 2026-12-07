"""Prompt and output format of the transcribe SALM (formatted/ data); the rules are in
transcribe_prompt.json.

Prompt (every setting always written, fixed order):
   <source> <auto> <target> <en>                                   source: <auto> or candidate tags; target: translate
   <text> <language_tags> <speakers> <timestamps>                  content
   <no_lowercase> <punctuation> <no_events> <no_disfluencies> <digits>   style
   <keywords> Olahoup, Jihaey                                      only with a biasing list
Output, a line per segment: ` <fr> <S1> [0.0] Bonjour Monsieur [1.5]`, each field only when asked for.
Every line starts with a space and every tag (<..>, [..]) has a single space before and after it
(none at the line end); after a sound event, a space only before a letter or a digit ("[inaudible],"): the
tokenizer has the tags with their space (" <fr>", like "▁Bonjour").

    from transcribe_prompt import compose, parse, format_line, parse_output
    compose({"source": ["fr", "en"], "language_tags": True})
"""
import json
import os
import re

SPEC = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "transcribe_prompt.json"),
                      encoding="utf-8"))
TOKENS = SPEC["tokens"]
FLAGS = SPEC["flags"]                     # flag -> [on token, off token]
LINES = SPEC["lines"]
DEFAULTS = SPEC["defaults"]
KEYWORDS = TOKENS["keywords"]
DECIMALS = SPEC["time_decimals"]
FLAG_OF = {tok: (flag, on) for flag, (t_on, t_off) in FLAGS.items() for tok, on in ((t_on, True), (t_off, False))}
TOKEN_RE = re.compile(r"<[a-z_]+>")
EVENT_BEFORE_RE = re.compile(r"\s*(\[[^\]\d][^\]]*\])")   # a sound event of the text, the spaces before it
EVENT_WORD_RE = re.compile(r"(\[[^\]\d][^\]]*\])\s*(?=[^\W_])")   # one before a letter or digit
EVENT_OTHER_RE = re.compile(r"(\[[^\]\d][^\]]*\])\s+(?=[^\w\s\[])")   # one before anything else (punctuation)
# groups: language, speaker, start, text, end
LINE_RE = re.compile(r"^\s?(?:<([a-z]{2,3})>\s?)?(?:<S(\d+)>\s?)?(?:\[(\d+(?:\.\d+)?)\]\s?)?(.*?)(?:\s?\[(\d+(?:\.\d+)?)\])?$")


def tokens_line(tokens):
    """` <a> <b>`: a space before each token."""
    return "".join(f" {t}" for t in tokens)


def compose(settings):
    """The prompt (without keywords) of {source: None | [tags], target: None | tag, <flag>: bool};
    a missing flag takes its default."""
    unknown = set(settings) - set(FLAGS) - {"source", "target"}
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    source = settings.get("source")
    first = [TOKENS["source"]] + ([f"<{l}>" for l in source] if source else [TOKENS["auto"]])
    if settings.get("target"):
        first += [TOKENS["target"], f"<{settings['target']}>"]
    lines = [first] + [[FLAGS[f][0 if settings.get(f, DEFAULTS[f]) else 1] for f in line] for line in LINES]
    return "\n".join(tokens_line(l) for l in lines)


def with_keywords(prompt, keywords):
    """The prompt with its last line ` <keywords> a, b`."""
    return f"{prompt}\n{keywords_line(', '.join(keywords))}"


def keywords_line(joined):
    """` <keywords> a, b` of the joined list."""
    return f"{tokens_line([KEYWORDS])} {joined}"


def is_prompt(text):
    return text.lstrip().startswith(TOKENS["source"])


def parse(prompt):
    """(settings, keywords) of a prompt (keywords: the text after <keywords>, or None), or None when
    it breaks the format."""
    if not is_prompt(prompt):
        return None
    lines = [l.strip() for l in prompt.strip("\n").split("\n")]
    keywords = None
    if lines[-1].startswith(KEYWORDS + " "):
        keywords = lines.pop()[len(KEYWORDS) + 1:].strip()
    if len(lines) != 1 + len(LINES):
        return None
    first = TOKEN_RE.findall(lines[0])
    if " ".join(first) != lines[0] or first[0] != TOKENS["source"]:
        return None
    settings, rest = {"source": None, "target": None}, first[1:]
    if TOKENS["target"] in rest:
        i = rest.index(TOKENS["target"])
        if len(rest) != i + 2:
            return None
        settings["target"], rest = rest[i + 1][1:-1], rest[:i]
    if rest != [TOKENS["auto"]]:
        if not rest or TOKENS["auto"] in rest:
            return None
        settings["source"] = [t[1:-1] for t in rest]
    for line, flags in zip(lines[1:], LINES):
        toks = TOKEN_RE.findall(line)
        if " ".join(toks) != line or [FLAG_OF.get(t, (None,))[0] for t in toks] != flags:
            return None
        settings.update(FLAG_OF[t] for t in toks)
    return settings, keywords


def time(x):
    return f"[{x:.{DECIMALS}f}]"


def format_line(lang=None, speaker=None, start=None, end=None, text=None):
    """` <fr> <S1> [0.0] text [1.5]` of the fields given (None: not asked for): a space before
    each field. In the text a sound event has a space before it ("j' [laughter]"), and after it
    only before a letter or a digit ("[inaudible] et", "[inaudible],")."""
    if text:
        text = EVENT_BEFORE_RE.sub(r" \1", text)
        text = EVENT_OTHER_RE.sub(r"\1", EVENT_WORD_RE.sub(r"\1 ", text)).strip()
    fields = [f"<{lang}>" if lang else "", f"<S{speaker}>" if speaker else "",
              time(start) if start is not None else "", text or "", time(end) if end is not None else ""]
    return "".join(f" {f}" for f in fields if f)


def parse_output(text):
    """[{lang, speaker, start, end, text}] of an output (None values: not written)."""
    out = []
    for line in text.split("\n"):
        m = LINE_RE.match(line)
        lang, speaker, start, words, end = m.groups()
        out.append({"lang": lang, "speaker": int(speaker) if speaker else None,
                    "start": float(start) if start else None, "end": float(end) if end else None,
                    "text": words})
    return out
