"""Whether an ASR instruction asks for a lowercase transcript.

The phrases come from the `nocasepunc` axis of compositional/<lang>.json: its values `lowercase`
(lowercase with punctuation) and `yes` (no case nor punctuation) ask for lowercase, `no` for a cased
transcript. A clause or sentence matches as a case-insensitive substring of the whitespace-normalised
instruction (so it is found inside a longer sentence). An instruction asks for lowercase when a
lowercase form matches and no cased one does; an instruction with none of them (another prompt
source) is taken as cased. A key-value prompt (kv.json) asks for lowercase
when it has a `Lowercase: yes` line, a transcribe prompt (transcribe_prompt.json) when it has <lowercase>.
"""
import glob
import json
import os
import sys
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv_prompts  # noqa: E402
import transcribe_prompt  # noqa: E402
from compose_asr_prompts import FORMS  # noqa: E402

COMPOSITIONAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compositional")
MIN_PHRASE_LEN = 8  # shorter phrases are too generic to match alone


def _norm(text):
    return " ".join(text.lower().split()).rstrip(".")


def _phrases(value):
    """The clauses and sentences of an axis value."""
    return {_norm(v) for form in FORMS for entry in value[form]
            for v in (entry.values() if isinstance(entry, dict) else [entry])}


def _load_forms(directory=COMPOSITIONAL):
    lower, cased = set(), set()
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        with open(path, encoding="utf-8") as f:
            axis = json.load(f)["axes"]["nocasepunc"]
        for value, phrases in (("lowercase", lower), ("yes", lower), ("no", cased)):
            phrases |= _phrases(axis[value])
    lower, cased = lower - cased, cased - lower
    return [p for p in sorted(lower) if len(p) >= MIN_PHRASE_LEN], [p for p in sorted(cased) if len(p) >= MIN_PHRASE_LEN]


LOWER_PHRASES, CASED_PHRASES = _load_forms()


@lru_cache(maxsize=200_000)
def asks_lowercase(instruction: str) -> bool:
    """True when the instruction (without the hotword list) asks for a lowercase transcript."""
    if transcribe_prompt.is_prompt(instruction):
        parsed = transcribe_prompt.parse(instruction)
        return parsed is not None and parsed[0]["lowercase"]
    if kv_prompts.is_kv(instruction):
        kv = kv_prompts.parse(instruction)
        return kv is not None and kv[1].get("Lowercase") == "yes"
    text = _norm(instruction)
    if any(p in text for p in CASED_PHRASES):
        return False
    return any(p in text for p in LOWER_PHRASES)
