"""Whether an ASR instruction asks for a lowercase transcript.

The phrases come from the `nocasepunc` axis of compositional/<lang>.json: its values `lowercase`
(lowercase with punctuation) and `yes` (no case nor punctuation) ask for lowercase, `no` for a cased
transcript. A clause or sentence matches as a case-insensitive substring of the whitespace-normalised
instruction (so it is found inside a longer sentence); a key-value form ("Case: lowercase" +
"Punctuation: yes") matches when all its lines are lines of the instruction, in any order and among
other lines. An instruction asks for lowercase when a lowercase form matches and no cased one does;
an instruction with none of them (another prompt source) is taken as cased.
"""
import glob
import json
import os
import re
from functools import lru_cache

COMPOSITIONAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compositional")
MIN_PHRASE_LEN = 8  # shorter phrases are too generic to match alone
LIST_PREFIX = re.compile(r"^(?:[-*•]|\d+[.)])\s+")


def _norm(text):
    return " ".join(text.lower().split()).rstrip(".")


def _forms(value):
    """(phrases, key-value blocks) of an axis value: the clauses and sentences, and each key-value
    form as a frozenset of its lines (one line can be shared by two values: "Punctuation: yes")."""
    phrases = set()
    for form in ("clause", "sentence"):
        for entry in value[form]:
            phrases.update(_norm(v) for v in (entry.values() if isinstance(entry, dict) else [entry]))
    blocks = {frozenset(_norm(line) for line in lines) for lines in value["kv"]}
    return phrases, blocks


def _load_forms(directory=COMPOSITIONAL):
    lower_p, lower_b, cased_p, cased_b = set(), set(), set(), set()
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        with open(path, encoding="utf-8") as f:
            axis = json.load(f)["axes"]["nocasepunc"]
        for value, phrases, blocks in (("lowercase", lower_p, lower_b), ("yes", lower_p, lower_b), ("no", cased_p, cased_b)):
            p, b = _forms(axis[value])
            phrases |= p
            blocks |= b
    lower_p, cased_p = lower_p - cased_p, cased_p - lower_p
    return ([p for p in sorted(lower_p) if len(p) >= MIN_PHRASE_LEN], lower_b - cased_b,
            [p for p in sorted(cased_p) if len(p) >= MIN_PHRASE_LEN], cased_b - lower_b)


LOWER_PHRASES, LOWER_BLOCKS, CASED_PHRASES, CASED_BLOCKS = _load_forms()


def _matches(text, lines, phrases, blocks):
    return any(p in text for p in phrases) or any(b <= lines for b in blocks)


@lru_cache(maxsize=200_000)
def asks_lowercase(instruction: str) -> bool:
    """True when the instruction (without the hotword list) asks for a lowercase transcript."""
    text = _norm(instruction)
    lines = {_norm(LIST_PREFIX.sub("", line)) for line in instruction.splitlines()}
    if _matches(text, lines, CASED_PHRASES, CASED_BLOCKS):
        return False
    return _matches(text, lines, LOWER_PHRASES, LOWER_BLOCKS)
