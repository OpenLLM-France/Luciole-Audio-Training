#!/usr/bin/env python3
"""Generate contextual-biasing (hotword) training manifests from ASR manifests.

This implements the *extraction-based* recipe for contextual-biasing data: for each
utterance, a list of hotwords is appended to the transcription instruction. The list
mixes

  * "positive" hotwords that are actually spoken in the utterance, and
  * "distractor" hotwords that are not spoken,

so that the model learns to *use* the context when a listed term is present and to
*ignore* it otherwise. A tunable fraction of utterances get a list in which no listed
term is spoken at all (hard negatives), to avoid teaching the model that it should
always emit one of the hotwords.

"hotwords" here means the bias list of a contextual-biasing / ASR-customization system, not a
wake word such as "Hey Siri". Common alternative names for the same thing:

  * bias terms / biasing words / bias list (most explicit for "contextual biasing")
  * boosting words / word boosting (NVIDIA Riva, NeMo)
  * keyterms (AssemblyAI)
  * phrase hints / speech adaptation (Google)
  * custom vocabulary / custom dictionary (Speechmatics, Rev)
  * phrase list (Azure)

Candidate hotwords are computed over *all* input manifests and include both single words
and multi-word expressions (named-entity phrases such as "Sciences du Langage", and strong
statistical collocations). A word is eligible when it is a proper noun, an acronym, or
simply rare; proper nouns, acronyms and phrases are favoured. Rarity is measured on
case-insensitive words, but hotwords keep their case-sensitive surface form ("Tomi",
"NASA"). The rarity cutoff is inferred so the natural share of utterances with no pool
hotword (word or entity phrase) is close to --target-no-positive. In --paired mode the
overall positive/negative balance of the output is then set by --target-positive-ratio,
by down-sampling the utterances that have no spoken candidate.

The hotword-prompt language is chosen per utterance: with --lang auto (default) it is
detected from the *instruction* with fastText (so a French transcription whose instruction
is in English gets an English prompt label); otherwise --lang is a fixed language code. A
single data/contexts/biasing_contexts.json holds a short list of labels per language.
fastText is unreliable on short instructions ("Transcris la parole" scores higher for
Italian than French): detection first looks the instruction up among the known ASR-context
templates (data/contexts/<LAN>_asr_contexts.json) and, for a prompt of at most 3 words, among the
short bases of data/contexts/compositional/<LAN>.json, which gives an exact language, and only
falls back to fastText biased toward the corpus-majority language via an empirical prior:
the per-prompt label is the argmax of p(lang|text) * prior[lang] (see --lang-prior /
--no-lang-prior and --lang-prior-strength). A key-value instruction (first line `Task:`,
data/contexts/kv.json) gets its list as a last `Keywords: a, b` line instead.

Examples whose transcription carries an anonymisation marker (e.g. PFC "Npers") are dropped by
default (--discard-anonymized, patterns in data/contexts/anonymization_patterns.json), and ordinary
common words of the audio language are kept out of the pool (--exclude-common-words).

Input manifests use the conversation format::

    {"id": ..., "conversations": [
        {"from": "User", "value": "<instruction>", "type": "text"},
        {"from": "User", "value": "<audio path>", "type": "audio", ...},
        {"from": "Assistant", "value": "<transcription>", "type": "text"}
    ]}

For every input ``<name>.jsonl`` two files are written next to the output:
``<name>_contextual_biasing.jsonl`` (the manifest) and
``<name>_contextual_biasing_README.txt`` (command line, parameters, detected-language
ratios, and the hotword list with per-hotword usage counts).

Example::

    python data/generation/generate_contextual_biasing.py \\
        $DATA_FOLDER/nemo/asr/fr/context/ACSYNT/train.jsonl \\
        --lid-model lid.176.ftz

Language identification uses a fastText model. To enable it::

    pip install fasttext            # or: pip install fasttext-wheel  (prebuilt wheels)

    # fastText language-ID model "lid.176" (download once):
    #   small, ~0.9 MB (recommended):
    wget -O lid.176.ftz https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz
    #   full, ~126 MB (slightly more accurate):
    wget -O lid.176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

The model path is taken from --lid-model, else $FASTTEXT_LID_MODEL, else
<contexts-dir>/lid.176.ftz (or .bin), else ./lid.176.ftz (or .bin).

Phonetic respelling (--respell-method g2p) uses Epitran for grapheme<->phoneme alignment::

    pip install epitran

This covers ar, de, es, fr, it, nl and pt. English (en) is handled by the rule engine instead:
Epitran's English alignment mis-assigns phonemes to letters, so its P2G swap produces non
pronunciation-preserving spellings ("Sir" -> "Rir"); flite is therefore not needed. No install is
needed for the rule engine (--respell-method rules).

Common-word filtering (--exclude-common-words, on by default) keeps ordinary high-frequency words
of the audio language out of the hotword pool. It uses bundled stopword lists plus word-frequency
data from wordfreq, which is required when the option is on::

    pip install wordfreq

Run with --no-exclude-common-words to skip this and avoid the dependency.

References (what each one informs):

  * Huang, Yarmohammadi, Khudanpur, Povey, "Improving Neural Biasing for Contextual Speech
    Recognition by Early Context Injection and Text Perturbation", Interspeech 2024
    (arXiv:2407.10303). Perturbs rare words with similar-sounding alternative spellings (in the
    reference AND the context) so the model relies on context. -> the --respell-* options, the
    "rules" respelling engine (respell.py), and the reference-perturbation in build_list_variant.
  * Mortensen, Dalmia, Littell, "Epitran: Precision G2P for Many Languages", LREC 2018.
    -> the grapheme<->phoneme alignment behind --respell-method g2p (respell.py).
  * Pundak, Sainath, Prabhavalkar, Kannan, Zhao, "Deep Context: End-to-End Contextual Speech
    Recognition" (CLAS), SLT 2018 (arXiv:1808.02480). Bias lists built from reference phrases
    plus distractors plus a no-bias option. -> the positives/distractors/no-hotword recipe in
    build_list_variant, --target-no-positive, and --paired.
  * Joulin, Grave, Bojanowski, Mikolov, "Bag of Tricks for Efficient Text Classification", 2016
    (fastText lid.176 model). -> language identification for --lang auto (LanguageIdentifier).
  * Speer et al., "wordfreq" (word-frequency data for many languages).
    -> common-word filtering for --exclude-common-words (make_common_word_predicate).
"""

from __future__ import annotations

import argparse
import atexit
import copy
import heapq
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import sys
import unicodedata
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

from respell import RespellEngine, match_leading_case

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "contexts"))
from kv_prompts import KV, is_kv as is_kv_legacy  # noqa: E402
from transcribe_prompt import KEYWORDS as KV_KEYWORDS, is_prompt, keywords_line  # noqa: E402
from prompt_casing import asks_lowercase  # noqa: E402

# A "word" is a run of unicode letters, keeping internal hyphens so hyphenated compounds
# stay whole ("mother-in-law", "Anglo-saxons"). Apostrophes still split off clitics
# ("l'", "d'", "qu'").
WORD_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)
# Sentence boundaries, used to tell a sentence-initial capital from a proper noun.
STRONG_END_RE = re.compile(r"[!?…]")  # always end a sentence
DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")  # 3.14 -> not a sentence end
# Abbreviations whose trailing dot is not a sentence end (title/reference abbreviations, so the
# following capitalised word, e.g. "M. Dupont", is a real proper noun, not a sentence start).
ABBREVIATIONS = {
    "m",
    "mm",
    "mme",
    "mmes",
    "mlle",
    "mlles",
    "mr",
    "dr",
    "pr",
    "me",
    "mgr",
    "st",
    "ste",
    "sts",
    "cf",
    "p",
    "pp",
    "fig",
    "vol",
    "no",
    "nos",
    "art",
    "chap",
    "éd",
    "env",
    "cie",
    "ca",
}


def is_sentence_break(gap: str, prev_surface: str) -> bool:
    """Whether the text between two word tokens ends a sentence (ignoring abbreviation dots like
    "M." and decimal dots like "3.14")."""
    if STRONG_END_RE.search(gap):
        return True
    if "." not in gap:
        return False
    if prev_surface and (prev_surface.lower() in ABBREVIATIONS or (len(prev_surface) == 1 and prev_surface.isupper())):
        return False  # abbreviation / initial, e.g. "M. Dupont", "J. S. Bach"
    return "." in DECIMAL_DOT_RE.sub("", gap)


# Lower-case function words allowed to bridge the capitalised tokens of a named entity
# (e.g. "Sciences du Langage", "Conseil d'Etat", "New York Times", "Marks and Spencer").
CONNECTORS = {
    "de",
    "du",
    "des",
    "d",
    "l",
    "le",
    "la",
    "les",
    "et",
    "of",
    "the",
    "and",
    "von",
    "van",
    "der",
    "den",
    "di",
    "da",
    "del",
    "della",
    "do",
    "dos",
    "e",
    "y",
    "und",
    "el",
    "lo",
}

# Hesitation / filler tokens kept out of hotwords and multi-word expressions (item: avoid
# disfluencies). Transcription-convention spellings across the supported languages.
FILLERS = {
    "euh",
    "heu",
    "hum",
    "heum",
    "hein",
    "ben",
    "bah",
    "bè",
    "beh",
    "mmh",
    "mh",
    "hmm",
    "hm",
    "ah",
    "oh",
    "eh",
    "ouais",
    "bof",
    "pff",
    "pfff",
    "enfin",
    "quoi",
    "bon",
    "uh",
    "uhm",
    "um",
    "umm",
    "erm",
    "er",
    "hmmm",
    "mm",
    "mmm",
    "yeah",
    "well",
    "like",
    "este",
    "pues",
    "bueno",
    "ehm",
    "mah",
    "boh",
    "cioè",
    "äh",
    "ähm",
    "öh",
}

# A lone trailing capital after a lower-case word ("frèresL", "étudesL", "petyteE") is almost always
# a glued annotation marker (laughter "L", overlap codes), not a real word.
ARTIFACT_TAIL_RE = re.compile(r"[a-zà-öø-ÿ][A-ZÀ-ÖØ-Þ]$")


def is_annotation_artifact(surface: str) -> bool:
    """True for a candidate surface that looks like a transcription-annotation artifact rather than a
    real word (a word with a single glued trailing capital, e.g. "étudesL", "demi-frèresL")."""
    return bool(ARTIFACT_TAIL_RE.search(surface))


def is_anonymized(text: str, patterns: list[re.Pattern]) -> bool:
    """True when the transcription carries an anonymisation marker (e.g. PFC "Npers", ACSYNT CVC)."""
    return any(p.search(text) for p in patterns)


# Recoverable transcription noise to strip in place (not whole-example discard): PFC leaves inline
# liaison-coding artifacts such as "on onze nVN etait" (natural text: "on etait"). Unlike anonymisation
# these are removable, so --discard-garbage deletes the matched spans and keeps the rest of the example.
DEFAULT_GARBAGE_PATTERNS = [r"\bonze nVN\b", r"\bonze nVO\b"]


def clean_garbage(text: str, patterns: list[re.Pattern]) -> str:
    """Remove garbage substrings from a transcription, collapsing the double space a removal leaves."""
    if not patterns:
        return text
    cleaned = text
    for pattern in patterns:
        cleaned = pattern.sub("", cleaned)
    if cleaned != text:
        cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned


@dataclass
class HotwordEntry:
    """One candidate hotword (single word or multi-word expression) in the pool."""

    key: str  # lower-cased form (words: "nasa"; phrases: "sciences du langage")
    surface: str  # case-sensitive form shown in the prompt
    weight: float  # sampling weight (rarity x category boost)
    freq: int  # corpus frequency (case-insensitive count)
    is_proper_noun: bool = False
    is_acronym: bool = False
    is_ngram: bool = False
    ngram_kind: str = ""  # "entity" or "colloc" for multi-word expressions


@dataclass
class _Stats:
    """Accumulator for a short end-of-run report."""

    n_augmented: int = 0
    n_skipped: int = 0
    n_anonymized: int = 0
    n_short: int = 0  # segments under --min-duration, not written out
    n_hard_negative: int = 0
    n_twins: int = 0
    n_dropped_noncandidate: int = 0  # pure-negative utterances dropped for positive/negative balance
    list_sizes: list[int] = field(default_factory=list)
    lang_counts: Counter = field(default_factory=Counter)
    used_present: Counter = field(default_factory=Counter)  # times a hotword was a spoken positive
    used_distractor: Counter = field(default_factory=Counter)  # times a hotword was an absent distractor
    # Per-spelling usage, keyed by (hotword key, exact spelling): present vs absent.
    present_spell: Counter = field(default_factory=Counter)
    absent_spell: Counter = field(default_factory=Counter)
    lang_prompts: dict = field(default_factory=lambda: defaultdict(set))  # detected lang -> distinct prompts
    n_confusable_lines: int = 0  # lines whose list holds at least one confusable distractor
    n_confusables: int = 0  # confusable distractors listed, over all lines
    confusable_examples: list = field(default_factory=list)  # (spoken word, listed confusable), first ones

    @property
    def mean_list_size(self) -> float:
        return sum(self.list_sizes) / len(self.list_sizes) if self.list_sizes else 0.0

    @property
    def hard_negative_ratio(self) -> float:
        return self.n_hard_negative / self.n_augmented if self.n_augmented else 0.0

    @property
    def positive_ratio(self) -> float:
        return (self.n_augmented - self.n_hard_negative) / self.n_augmented if self.n_augmented else 0.0

    def merge(self, other: _Stats) -> None:
        """Fold another segment's stats into this one (for within-file parallelism)."""
        self.n_augmented += other.n_augmented
        self.n_skipped += other.n_skipped
        self.n_anonymized += other.n_anonymized
        self.n_short += other.n_short
        self.n_hard_negative += other.n_hard_negative
        self.n_twins += other.n_twins
        self.n_dropped_noncandidate += other.n_dropped_noncandidate
        self.list_sizes.extend(other.list_sizes)
        self.lang_counts.update(other.lang_counts)
        self.used_present.update(other.used_present)
        self.used_distractor.update(other.used_distractor)
        self.present_spell.update(other.present_spell)
        self.absent_spell.update(other.absent_spell)
        self.n_confusable_lines += other.n_confusable_lines
        self.n_confusables += other.n_confusables
        room = CONFUSABLE_EXAMPLES - len(self.confusable_examples)
        self.confusable_examples.extend(other.confusable_examples[: max(room, 0)])
        for lang, prompts in other.lang_prompts.items():
            current = self.lang_prompts[lang]
            for prompt in prompts:
                if len(current) >= 2000:
                    break
                current.add(prompt)


# --------------------------------------------------------------------------------------
# Manifest helpers
# --------------------------------------------------------------------------------------
def iter_jsonl(path: Path):
    """Yield (line_number, parsed_record) for each non-empty line of a jsonl file."""
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            yield i, json.loads(line)


def get_transcription(record: dict) -> str | None:
    """Return the last Assistant text turn (the reference transcription), or None."""
    conversations = record.get("conversations")
    if not isinstance(conversations, list):
        return None
    for turn in reversed(conversations):
        if turn.get("from") == "Assistant" and turn.get("type", "text") == "text":
            value = turn.get("value")
            return value if isinstance(value, str) else None
    return None


def get_instruction_index(record: dict) -> int | None:
    """Return the index of the first User text turn (the instruction), or None."""
    conversations = record.get("conversations")
    if not isinstance(conversations, list):
        return None
    for idx, turn in enumerate(conversations):
        if turn.get("from") == "User" and turn.get("type", "text") == "text":
            return idx
    return None


def set_transcription(record: dict, text: str) -> None:
    """Overwrite the last Assistant text turn (used for reference-perturbation respelling)."""
    for turn in reversed(record.get("conversations", [])):
        if turn.get("from") == "Assistant" and turn.get("type", "text") == "text":
            turn["value"] = text
            return


# --------------------------------------------------------------------------------------
# Tokenisation and proper-noun / acronym detection
# --------------------------------------------------------------------------------------
def iter_tokens(text: str):
    """Yield (surface, start, end, is_sentence_start) for each word token of ``text``."""
    prev_end = 0
    prev_surface = ""
    first = True
    for match in WORD_RE.finditer(text):
        gap = text[prev_end : match.start()]
        is_start = first or is_sentence_break(gap, prev_surface)
        yield match.group(0), match.start(), match.end(), is_start
        prev_end = match.end()
        prev_surface = match.group(0)
        first = False


def tokenize_with_positions(text: str) -> list[tuple[str, bool]]:
    """Split ``text`` into (surface, is_sentence_start) word tokens."""
    return [(surface, is_start) for surface, _, _, is_start in iter_tokens(text)]


def lower_tokens(text: str) -> list[str]:
    """Ordered lower-cased word tokens of ``text``."""
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


def is_acronym_surface(surface: str) -> bool:
    """True for an all-caps token of length >= 2 (e.g. ``NASA``, ``SNCF``)."""
    return len(surface) >= 2 and surface.isupper()


def starts_upper(surface: str) -> bool:
    """True when the first character is an upper-case letter."""
    return bool(surface) and surface[:1] != surface[:1].lower()


def is_entity_token(surface: str, is_start: bool) -> bool:
    """A token that looks like part of a named entity: capitalised mid-sentence, or acronym.

    Single-letter capitals (initials, speaker/annotation markers like "L", "E") are excluded.
    """
    if is_acronym_surface(surface):
        return True
    return len(surface) >= 2 and starts_upper(surface) and not is_start


# A gap between two tokens of the same expression may hold only whitespace, hyphens or
# apostrophes (so "Saint-Sernin" and "Conseil d'Etat" survive, but a comma breaks the run).
CLEAN_GAP_RE = re.compile(r"^[\s'’‑–-]*$")


def clean_gap(text: str, a_end: int, b_start: int) -> bool:
    """True when the text between two tokens contains no expression-breaking punctuation."""
    return bool(CLEAN_GAP_RE.match(text[a_end:b_start]))


def has_phrase(toks: list[str], phrase_by_len: dict[int, set]) -> bool:
    """True when any phrase in ``phrase_by_len`` occurs as a contiguous run of ``toks``."""
    for size, keyset in phrase_by_len.items():
        for i in range(len(toks) - size + 1):
            if tuple(toks[i : i + size]) in keyset:
                return True
    return False


# --------------------------------------------------------------------------------------
# Multi-word expression detection
# --------------------------------------------------------------------------------------
def _common_prefix_len(a: str, b: str) -> int:
    n = 0
    for ca, cb in zip(a, b, strict=False):
        if ca != cb:
            break
        n += 1
    return n


def has_internal_stutter(tokens: tuple[str, ...]) -> bool:
    """True when two tokens are (near-)duplicates: identical ("et et", "Mazamet ... Mazamet"),
    one a prefix of the other, or sharing a long common prefix ("anglo-sas"/"anglo-saxons")."""
    for a in range(len(tokens)):
        for b in range(a + 1, len(tokens)):
            x, y = tokens[a], tokens[b]
            if x == y:
                return True
            cpl = _common_prefix_len(x, y)
            if cpl >= 4 and cpl >= 0.7 * min(len(x), len(y)):
                return True
    return False


def is_hyphen_stutter(key: str) -> bool:
    """True for a hyphenated token whose parts repeat or near-repeat ("au-au", "nord-amé-nord")."""
    if "-" not in key:
        return False
    parts = key.split("-")
    return len(set(parts)) < len(parts) or has_internal_stutter(tuple(parts))


def iter_entity_phrases(text: str, max_n: int):
    """Yield (token_tuple_lower, surface) for named-entity phrases in ``text``.

    A phrase is a maximal run of entity tokens (capitalised mid-sentence, or acronym) that
    may be bridged by lower-case connectors, trimmed to its entity tokens, with >= 2 of them.
    """
    toks = list(iter_tokens(text))
    n = len(toks)
    i = 0
    while i < n:
        surface_i, _, _, start_i = toks[i]
        if not is_entity_token(surface_i, start_i):
            i += 1
            continue
        last_entity = i
        k = i + 1
        while k < n and (k - i) < max_n:
            if not clean_gap(text, toks[k - 1][2], toks[k][1]):
                break  # punctuation (e.g. a comma) ends the entity run
            surface_k, _, _, start_k = toks[k]
            if is_entity_token(surface_k, start_k):
                last_entity = k
                k += 1
            elif surface_k.lower() in CONNECTORS:
                k += 1
            else:
                break
        n_entities = sum(1 for t in range(i, last_entity + 1) if is_entity_token(toks[t][0], toks[t][3]))
        if last_entity > i and n_entities >= 2:
            key = tuple(toks[t][0].lower() for t in range(i, last_entity + 1))
            if not has_internal_stutter(key) and not any(t in FILLERS for t in key):
                surface = text[toks[i][1] : toks[last_entity][2]]
                yield key, surface
        i = last_entity + 1


def split_sentences(toks: list[tuple[str, int, int, bool]]):
    """Split a token list (from iter_tokens) into per-sentence sublists."""
    sentence: list[tuple[str, int, int, bool]] = []
    for tok in toks:
        if tok[3] and sentence:  # is_sentence_start
            yield sentence
            sentence = []
        sentence.append(tok)
    if sentence:
        yield sentence


# --------------------------------------------------------------------------------------
# Corpus scan and pool construction
# --------------------------------------------------------------------------------------
def scan_corpus(paths: list[Path], args: argparse.Namespace):
    """First pass: single-word statistics, and named-entity phrase counts."""
    freq: Counter[str] = Counter()
    n_nonstart: Counter[str] = Counter()
    n_nonstart_cap: Counter[str] = Counter()
    n_acronym: Counter[str] = Counter()
    surfaces: dict[str, Counter[str]] = defaultdict(Counter)
    nonstart_surfaces: dict[str, Counter[str]] = defaultdict(Counter)  # casing away from sentence starts
    doc_freq: Counter[str] = Counter()  # number of transcriptions containing the word
    repair: Counter[str] = Counter()  # token is a strict prefix of the next token (disfluency)
    entity_freq: Counter[tuple] = Counter()
    entity_surf: dict[tuple, Counter[str]] = defaultdict(Counter)
    collect_entities = args.ngrams != "none"

    for path in paths:
        for _, record in iter_jsonl(path):
            text = get_transcription(record)
            if text:
                text = clean_garbage(text, args.garbage_patterns)
            if not text or is_anonymized(text, args.anon_patterns):
                continue
            toks = tokenize_with_positions(text)
            seen: set[str] = set()
            for i, (surface, is_start) in enumerate(toks):
                key = surface.lower()
                if len(key) < args.min_word_len:
                    continue
                freq[key] += 1
                seen.add(key)
                surfaces[key][surface] += 1
                if is_acronym_surface(surface):
                    n_acronym[key] += 1
                if not is_start:
                    n_nonstart[key] += 1
                    nonstart_surfaces[key][surface] += 1
                    if starts_upper(surface):
                        n_nonstart_cap[key] += 1
                if i + 1 < len(toks):
                    nxt = toks[i + 1][0].lower()
                    if len(nxt) > len(key) and nxt.startswith(key):
                        repair[key] += 1
            for key in seen:
                doc_freq[key] += 1
            if collect_entities:
                for key, surface in iter_entity_phrases(text, args.ngram_max_n):
                    entity_freq[key] += 1
                    entity_surf[key][surface] += 1
    return (
        freq,
        n_nonstart,
        n_nonstart_cap,
        n_acronym,
        surfaces,
        nonstart_surfaces,
        doc_freq,
        repair,
        entity_freq,
        entity_surf,
    )


def classify_keys(freq, n_nonstart, n_nonstart_cap, n_acronym, surfaces, audio_lang, args):
    """Return {key: (is_proper_noun, is_acronym)} for eligible keys, plus their set.

    Proper nouns are told from sentence-initial capitals by looking at mid-sentence (non-start)
    capitalisation only; a word seen *only* at sentence starts but always capitalised is taken as a
    proper noun too. In German every noun is capitalised, so capitalisation is not a proper-noun
    signal there and is ignored (eligibility then rests on rarity and acronyms).
    """
    german = audio_lang == "de"
    classification: dict[str, tuple[bool, bool]] = {}
    proper_or_acronym: set[str] = set()
    for key, count in freq.items():
        if count < args.min_count:
            continue
        is_acronym = n_acronym[key] / count >= 0.5
        if german:
            is_proper = False
        elif n_nonstart[key] > 0:
            is_proper = n_nonstart_cap[key] / n_nonstart[key] >= args.proper_ratio
        else:
            # Only ever at sentence starts: proper noun if always capitalised (never seen lower-case).
            is_proper = all(starts_upper(s) for s in surfaces[key])
        classification[key] = (is_proper, is_acronym)
        if is_proper or is_acronym:
            proper_or_acronym.add(key)
    return classification, proper_or_acronym


def collect_empty_stats(
    paths, proper_or_acronym, rank_of, eligible_keys, entity_by_len, anon_patterns, garbage_patterns
):
    """Second pass: per augmentable utterance that has no proper noun/acronym and no entity
    phrase, record the rank of its rarest eligible word. Returns (N, rmax_list).
    """
    n_total = 0
    pnless_rmax: list[int] = []
    for path in paths:
        for _, record in iter_jsonl(path):
            text = get_transcription(record)
            if text is not None:
                text = clean_garbage(text, garbage_patterns)
            if text is None or get_instruction_index(record) is None:
                continue
            if is_anonymized(text, anon_patterns):
                continue
            n_total += 1
            toks = lower_tokens(text)
            keyset = set(toks)
            if keyset & proper_or_acronym:
                continue
            if entity_by_len and has_phrase(toks, entity_by_len):
                continue
            ranks = [rank_of[k] for k in keyset if k in eligible_keys]
            pnless_rmax.append(max(ranks) if ranks else -1)
    return n_total, pnless_rmax


def prefix_disfluency_keys(freq: Counter, max_count: int = 2, factor: float = 3.0, min_completion: int = 3) -> set[str]:
    """Rare words that are a strict prefix of a much more frequent word (e.g. 'racont' ->
    'racontent', 'ain' -> 'ainsi'): likely interrupted-word disfluencies."""
    vocab = sorted(freq)
    out: set[str] = set()
    for w in vocab:
        count = freq[w]
        if count > max_count:
            continue
        threshold = max(min_completion, factor * count)
        k = bisect_left(vocab, w) + 1  # words with prefix w sort right after w itself
        while k < len(vocab) and vocab[k].startswith(w):
            if len(vocab[k]) > len(w) and freq[vocab[k]] >= threshold:
                out.add(w)
                break
            k += 1
    return out


def choose_cutoff(pnless_rmax: list[int], n_total: int, target: float) -> tuple[int, float]:
    """Infer the rarity cutoff rank K so the natural no-hotword rate approaches ``target``.

    A word is "rare" when its frequency rank is >= K; raising K shrinks the pool and raises
    the natural rate (monotonic). Returns (K, natural_rate).
    """
    if n_total == 0 or not pnless_rmax:
        return 0, 0.0
    sorted_r = sorted(pnless_rmax)
    m = len(sorted_r)
    desired = int(target * n_total)
    cutoff = sorted_r[-1] + 1 if desired >= m else sorted_r[desired]
    cutoff = max(cutoff, 0)
    natural = bisect_left(sorted_r, cutoff) / n_total
    return cutoff, natural


def choose_surface(nonstart_counts: Counter[str], all_counts: Counter[str]) -> str:
    """Canonical case-sensitive form: the most common casing away from sentence starts (so a
    sentence-initial capital does not win), falling back to the overall most common form."""
    counts = nonstart_counts or all_counts
    return counts.most_common(1)[0][0]


def build_word_pool(
    freq,
    surfaces,
    nonstart_surfaces,
    classification,
    rank_of,
    cutoff,
    total_tokens,
    disfluency_keys,
    args,
    doc_freq=None,
    n_docs=0,
    stopwords=frozenset(),
    is_common=None,
):
    """Single-word pool: proper nouns, acronyms, and words rarer than the cutoff.

    Excludes words that are too frequent to be useful bias terms (a doc-frequency cap, which drops
    ubiquitous capitalised words like "Monsieur"/"Commission"), and ordinary common words / stopwords
    of the audio language (kept only when they are proper nouns or acronyms)."""
    pool: list[HotwordEntry] = []
    max_df = n_docs * args.max_docfreq_ratio if (doc_freq is not None and n_docs) else None
    for key, count in freq.items():
        if count < args.min_count or key in disfluency_keys:
            continue
        is_proper, is_acronym = classification[key]
        is_rare = rank_of[key] >= cutoff
        if not (is_proper or is_acronym or is_rare):
            continue
        if max_df is not None and doc_freq.get(key, 0) > max_df:
            continue  # ubiquitous word: no biasing value
        if not (is_proper or is_acronym) and (key in stopwords or (is_common is not None and is_common(key))):
            continue  # ordinary common word / stopword of the audio language
        if not (is_proper or is_acronym) and len(key) < args.min_rare_word_len:
            continue  # short ordinary word / transcription fragment (na, pr, dé); keep acronyms & names
        surface = choose_surface(nonstart_surfaces[key], surfaces[key])
        idf = math.log((total_tokens + 1.0) / (count + 1.0)) + 1e-3
        if is_acronym:
            boost = args.acronym_boost
        elif is_proper:
            boost = args.proper_noun_boost
        else:
            boost = 1.0
        pool.append(HotwordEntry(key, surface, idf * boost, count, is_proper, is_acronym))
    return pool


def build_entity_pool(entity_freq, entity_surf, total_tokens, args) -> list[HotwordEntry]:
    """Pool entries for named-entity phrases."""
    pool: list[HotwordEntry] = []
    for key, count in entity_freq.items():
        surface = entity_surf[key].most_common(1)[0][0]
        idf = math.log((total_tokens + 1.0) / (count + 1.0)) + 1e-3
        pool.append(
            HotwordEntry(" ".join(key), surface, idf * args.ngram_boost, count, is_ngram=True, ngram_kind="entity")
        )
    return pool


def extract_collocations(
    paths, freq, word_pool_keys, proper_or_acronym, entity_keys, total_tokens, args
) -> list[HotwordEntry]:
    """Third pass: strong statistical collocations of common words anchored on a rare word.

    A collocation is a *contiguous* run of content tokens (only whitespace between them, so it
    never crosses a comma or other punctuation), none of which is a proper noun or acronym
    (those are left to entity detection), with at least one rare pool word to anchor it. The
    anchor guarantees a collocation never adds coverage beyond the words, so it does not
    perturb the inferred no-hotword rate.
    """
    colloc_freq: Counter[tuple] = Counter()
    colloc_surf: dict[tuple, Counter[str]] = defaultdict(Counter)
    max_n = min(args.ngram_max_n, 3)

    for path in paths:
        for _, record in iter_jsonl(path):
            text = get_transcription(record)
            if text:
                text = clean_garbage(text, args.garbage_patterns)
            if not text or is_anonymized(text, args.anon_patterns):
                continue
            for sentence in split_sentences(list(iter_tokens(text))):
                for size in range(2, max_n + 1):
                    for j in range(len(sentence) - size + 1):
                        window = sentence[j : j + size]
                        if any(len(w[0]) < args.min_word_len for w in window):
                            continue
                        if any(not clean_gap(text, a[2], b[1]) for a, b in zip(window, window[1:], strict=False)):
                            continue  # punctuation between tokens: not a contiguous expression
                        keys = tuple(w[0].lower() for w in window)
                        if keys in entity_keys or any(k in proper_or_acronym for k in keys):
                            continue
                        if any(k in FILLERS for k in keys):
                            continue  # a filler in the run -> disfluent expression, not a collocation
                        if has_internal_stutter(keys) or not any(k in word_pool_keys for k in keys):
                            continue
                        colloc_freq[keys] += 1
                        colloc_surf[keys][text[window[0][1] : window[-1][2]]] += 1

    pool: list[HotwordEntry] = []
    for key, count in colloc_freq.items():
        if count < args.ngram_min_count:
            continue
        denom = 1.0
        for tok in key:
            denom *= freq.get(tok, 1)
        pmi = math.log2((count * total_tokens ** (len(key) - 1)) / denom)
        if pmi < args.ngram_min_pmi:
            continue
        surface = colloc_surf[key].most_common(1)[0][0]
        idf = math.log((total_tokens + 1.0) / (count + 1.0)) + 1e-3
        pool.append(
            HotwordEntry(" ".join(key), surface, idf * args.ngram_boost, count, is_ngram=True, ngram_kind="colloc")
        )
    return pool


def trim_collocations(pool, word_pool_keys, entity_keys, stopwords):
    """Drop function words at the edges of collocations ("of photosynthesis" -> dropped, a single
    word; "the immune system" -> "immune system"). A trimmed collocation must keep a rare pool word
    and not duplicate another phrase. Returns (pool, number trimmed)."""
    kept: dict[str, HotwordEntry] = {}
    n_trimmed = 0
    for entry in pool:
        toks = entry.key.split(" ")
        lo, hi = 0, len(toks)
        while hi - lo >= 2 and toks[lo] in stopwords:
            lo += 1
        while hi - lo >= 2 and toks[hi - 1] in stopwords:
            hi -= 1
        if (lo, hi) != (0, len(toks)):
            n_trimmed += 1
            toks = toks[lo:hi]
            if len(toks) < 2 or not any(t in word_pool_keys for t in toks):
                continue
            entry.key = " ".join(toks)
            entry.surface = slice_surface(entry.surface, lo, hi)
        if entry.key in entity_keys or entry.key in kept:
            continue
        kept[entry.key] = entry
    return list(kept.values()), n_trimmed


def count_phrase_frequencies(
    paths, phrase_by_len: dict[int, set], anon_patterns, garbage_patterns
) -> tuple[Counter, Counter, dict]:
    """Count case-insensitive occurrences of each phrase, how many transcriptions hold it, and the
    actual surfaces it appears with (to pick a canonical spelling that matches real casing)."""
    counts: Counter[str] = Counter()
    doc_counts: Counter[str] = Counter()
    surfaces: dict[str, Counter] = defaultdict(Counter)
    for path in paths:
        for _, record in iter_jsonl(path):
            text = get_transcription(record)
            if text:
                text = clean_garbage(text, garbage_patterns)
            if not text or is_anonymized(text, anon_patterns):
                continue
            spans = list(iter_tokens(text))
            toks = [s.lower() for s, _, _, _ in spans]
            seen: set[str] = set()
            for size, keyset in phrase_by_len.items():
                for i in range(len(toks) - size + 1):
                    window = tuple(toks[i : i + size])
                    if window not in keyset:
                        continue
                    # Only count a contiguous occurrence (no comma/punctuation between the tokens), so a
                    # phrase surface never spans a comma ("Madame la Présidente, de").
                    if any(not clean_gap(text, spans[j][2], spans[j + 1][1]) for j in range(i, i + size - 1)):
                        continue
                    key = " ".join(window)
                    surfaces[key][text[spans[i][1] : spans[i + size - 1][2]]] += 1
                    counts[key] += 1
                    seen.add(key)
            for key in seen:
                doc_counts[key] += 1
    return counts, doc_counts, surfaces


# Elided function words, split off by the tokenizer ("l'Europe" -> "l", "europe"), trimmed like stopwords.
ELIDED_FUNCTION_WORDS = {
    "fr": {"l", "d", "j", "qu", "n", "s", "c", "m", "t", "jusqu", "lorsqu", "puisqu", "quoiqu"},
    "it": {"l", "dell", "all", "dall", "nell", "sull", "coll", "un", "quell", "quest"},
}


def edge_function_words(contexts_dir: Path, lang: str) -> set[str]:
    """Stopwords of ``lang`` plus its elided forms, for trimming phrase edges."""
    return load_stopwords(contexts_dir, lang) | ELIDED_FUNCTION_WORDS.get(lang, set())


def trim_edge_stopwords(key: tuple, surfaces: Counter, stopwords: set[str]) -> tuple[int, int]:
    """Token range [lo, hi) of ``key`` without the function words at its edges that are written
    lower-case in most occurrences ("en France", "the United States"); a capitalised one is part of
    the name ("Le Havre", "La Paz") and stays. Surfaces are the phrase's occurrences with counts."""
    split = [([m.group(0) for m in WORD_RE.finditer(surf)], c) for surf, c in surfaces.items()]
    split = [(toks, c) for toks, c in split if len(toks) == len(key)]
    total = sum(c for _, c in split)

    def lower_case(i: int) -> bool:
        return not total or sum(c for toks, c in split if toks[i].islower()) / total >= 0.5

    lo, hi = 0, len(key)
    while hi - lo >= 2 and key[lo] in stopwords and lower_case(lo):
        lo += 1
    while hi - lo >= 2 and key[hi - 1] in stopwords and lower_case(hi - 1):
        hi -= 1
    return lo, hi


def slice_surface(surface: str, lo: int, hi: int) -> str:
    """Tokens [lo, hi) of ``surface`` with their original gaps ("Côte d'Ivoire" keeps its apostrophe)."""
    spans = [(m.start(), m.end()) for m in WORD_RE.finditer(surface)]
    if hi > len(spans) or lo >= hi:
        return surface
    return surface[spans[lo][0] : spans[hi - 1][1]]


def cased_share(surfaces: Counter) -> float:
    """Share of occurrences with a capital past the first letter ("Freebox Delta", "CERN"), so a
    sentence-initial capital alone ("Parce que") does not count."""
    total = sum(surfaces.values())
    if not total:
        return 1.0
    return sum(c for surf, c in surfaces.items() if surf[1:] != surf[1:].lower()) / total


def present_pool_keys(text: str, pool_by_key: dict[str, HotwordEntry], phrase_by_len: dict[int, set]) -> set[str]:
    """Pool hotwords (words and phrases) spoken in ``text`` (case-insensitive)."""
    toks = lower_tokens(text)
    present = set(toks) & pool_by_key.keys()
    for size, keyset in phrase_by_len.items():
        for i in range(len(toks) - size + 1):
            window = tuple(toks[i : i + size])
            if window in keyset:
                present.add(" ".join(window))
    return present


CONFUSABLE_MIN_LEN = 5  # shorter words have too many neighbours to make a meaningful near-miss
CONFUSABLE_EXAMPLES = 40  # (spoken word, confusable) pairs kept for the README


_DOUBLE_CONSONANT_RE = re.compile(r"([^aeiou\W\d])\1+")


def confusion_form(text: str) -> str:
    """Lower-cased form without accents, punctuation or doubled consonants, for spelling distance
    (doubled vowels stay: "beet" and "bet" are different words)."""
    s = unicodedata.normalize("NFKD", text.lower())
    s = "".join(ch for ch in s if ch == " " or (ch.isalnum() and not unicodedata.combining(ch)))
    return _DOUBLE_CONSONANT_RE.sub(r"\1", " ".join(s.split()))


@lru_cache(maxsize=None)
def flat_form(text: str) -> str:
    """``confusion_form`` without spaces: "mettreen place", "mettre en place" and "Mettre-en-place" agree."""
    return confusion_form(text).replace(" ", "")


SPOKEN_FLAT_MAX_N = 6  # longest run of spoken tokens matched against a listed term


def spoken_flat_forms(text: str) -> set[str]:
    """``flat_form`` of every run of up to SPOKEN_FLAT_MAX_N spoken tokens. A distractor in this set is
    the spoken text with spaces moved or dropped: it is heard, so it cannot be a distractor."""
    toks = confusion_form(text).split()
    return {"".join(toks[i:j]) for i in range(len(toks)) for j in range(i + 1, min(i + SPOKEN_FLAT_MAX_N, len(toks)) + 1)}


PLURAL_FEMININE_ENDINGS = ("s", "x", "e", "es")


def _plural_or_feminine(a: str, b: str) -> bool:
    """True when one form is the other plus a plural or feminine ending ("count"/"counts",
    "ministre"/"ministres", "invité"/"invitée"): the same word, often not audible."""
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    return long.startswith(short) and long[len(short) :] in PLURAL_FEMININE_ENDINGS


# Spellings of the same sound, applied in order to a confusion_form: two words with the same result are
# taken for homophones ("earnest"/"Ernest", "Renaud"/"Renault") and never listed as each other's
# near-miss. Coarse on purpose: a homophone listed as absent would contradict the respelled positives.
_SILENT_H = (r"(?<=[^cs ])h|\bh", "")  # th = t, initial h silent; English pronounces both
_SOUND_RULES_COMMON = [
    (r"ph", "f"), (r"ck", "k"), (r"qu", "k"), (r"q", "k"), (r"c(?=[eiy])", "s"), (r"c(?!h)", "k"), (r"y", "i"),
]
_SOUND_RULES = {
    "en": [(r"wh", "w"), (r"rh", "r"), (r"(?<=[^aeiou ])e\b", "")],
    "fr": [_SILENT_H, (r"(?:er|ez)\b", "e"), (r"ie(?=[^aeiou ])", "i"), (r"eau", "o"), (r"au", "o"), (r"ai|ei", "e"),
           (r"z", "s"), (r"[sx]\b", ""), (r"(?<=[aeioun])[dt]\b", ""), (r"(?<=[^aeiou ])e\b", ""),
           (r"(?<=[aeiou])s(?=[aeiou])", "z")],
    "es": [_SILENT_H, (r"z", "s"), (r"v", "b"), (r"ll", "i")],
    "it": [_SILENT_H],
    "pt": [_SILENT_H, (r"z", "s")],
    "de": [_SILENT_H, (r"ie", "i"), (r"v", "f"), (r"tz", "z"), (r"dt\b|d\b", "t")],
    "nl": [_SILENT_H, (r"ij", "ei"), (r"v", "f"), (r"d\b", "t")],
}


def sound_form(form: str, lang: str) -> str:
    """Coarse pronunciation key of a confusion_form (see _SOUND_RULES); Arabic and unknown
    languages only get the common rules."""
    for pattern, repl in _SOUND_RULES_COMPILED.get(lang, _SOUND_RULES_COMPILED[""]):
        form = pattern.sub(repl, form)
    return _DOUBLE_CONSONANT_RE.sub(r"\1", form)


_SOUND_RULES_COMPILED = {
    lang: [(re.compile(p), r) for p, r in _SOUND_RULES_COMMON + extra]
    for lang, extra in {**_SOUND_RULES, "": [_SILENT_H]}.items()
}


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, or ``limit + 1`` as soon as it exceeds ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


class ConfusableIndex:
    """Pool hotwords written almost like a spoken word or phrase.

    The model tends to write a listed term in place of a spoken word that sounds like it. Listing such
    near-misses as distractors, while the reference keeps the spoken word, teaches it to copy a term
    only when the audio matches. Closeness is a spelling distance on ``confusion_form`` (1 edit, 2 from
    8 letters, words of 5 letters or more; plain words must be known to wordfreq): language-agnostic
    and cheap, and close spellings are mostly
    close sounds. A candidate is rejected when it sounds the same (same ``sound_form`` once spaces are dropped: doubled
    consonants, accents, c/k, ph/f, silent endings...), when it is a plural or feminine of the spoken word (or the
    reverse), or when the spoken word is one of its own respellings, which the generator treats as the
    same pronunciation.

    Lookup is a symmetric-delete index (every form and its one-letter deletions), checked with the
    exact distance."""

    def __init__(self, pool: list[HotwordEntry], spellings: dict, stopwords: set[str], max_n: int, lang: str):
        # Only real words become near-misses: names, acronyms, phrases, or words wordfreq knows. Caption typos
        # ("vraimentl", "appellel") are rare, so they reach the pool, but they are not words a user would list.
        try:
            from wordfreq import zipf_frequency
        except ImportError:
            zipf_frequency = None
        self.pool = pool
        self.lang = lang
        self.stopwords = stopwords
        self.max_n = max_n
        self.forms: list[str] = []
        self.sounds: list[str] = []
        self.respellings: list[frozenset] = []
        self.index: dict[str, list[int]] = defaultdict(list)
        self.lengths: set[int] = set()  # token counts of indexed entries
        for i, entry in enumerate(pool):
            form = confusion_form(entry.key)
            self.forms.append(form)
            self.sounds.append(sound_form(form, lang))
            self.respellings.append(frozenset(confusion_form(v) for v in spellings.get(entry.key, ())))
            if len(form.replace(" ", "")) < CONFUSABLE_MIN_LEN:
                continue
            known = entry.is_proper_noun or entry.is_acronym or entry.is_ngram
            if not known and zipf_frequency is not None and zipf_frequency(entry.key, lang) <= 0:
                continue
            self.lengths.add(len(entry.key.split(" ")))
            for d in self._deletes(form):
                self.index[d].append(i)

    @staticmethod
    def _deletes(form: str) -> set[str]:
        return {form} | {form[:k] + form[k + 1 :] for k in range(len(form))}

    def find(self, text: str, present_keys: set[str]) -> dict[str, tuple[HotwordEntry, str]]:
        """Confusable pool entries for ``text``: key -> (entry, spoken word or phrase it imitates)."""
        toks = lower_tokens(text)
        found: dict[str, tuple[HotwordEntry, str]] = {}
        stop = self.stopwords
        for n in self.lengths:
            if n > self.max_n:
                continue
            for i in range(len(toks) - n + 1):
                first, last = toks[i], toks[i + n - 1]
                if first in stop or last in stop:
                    continue
                spoken = " ".join(toks[i : i + n])
                form = confusion_form(spoken)
                if len(form.replace(" ", "")) < CONFUSABLE_MIN_LEN:
                    continue
                limit = 1 if len(form) < 8 else 2
                sound = sound_form(form, self.lang)
                for d in self._deletes(form):
                    for j in self.index.get(d, ()):
                        entry = self.pool[j]
                        if entry.key in found or entry.key in present_keys:
                            continue
                        cand = self.forms[j]
                        # Spaces are not heard: "mettreen place" is "mettre en place", "peut etre" is "peutetre".
                        if cand.replace(" ", "") == form.replace(" ", "") or self.sounds[j].replace(
                            " ", ""
                        ) == sound.replace(" ", ""):
                            continue
                        if _plural_or_feminine(form, cand):
                            continue
                        if form in self.respellings[j]:
                            continue
                        if 0 < _edit_distance(form, cand, limit) <= limit:
                            found[entry.key] = (entry, spoken)
        return found


# --------------------------------------------------------------------------------------
# Sampling utilities
# --------------------------------------------------------------------------------------
class WeightedSampler:
    """Weighted sampling without replacement over a fixed pool.

    Two regimes, so the cost stays low whether a list wants a handful of distractors or most of
    the pool: for a small ``k`` it draws in batches with the C-level ``random.choices`` and rejects
    duplicates (cheap when few are needed); for a large ``k`` (a big fraction of the pool) it takes
    the top ``k`` by Efraimidis-Spirakis key over the whole pool, which is weighted, exact, and
    ``O(pool)`` regardless of ``k`` (so it never degenerates into coupon-collector rejection)."""

    def __init__(self, pool: list[HotwordEntry], rng: random.Random):
        self.pool = pool
        self.rng = rng
        self.cumulative = list(accumulate(e.weight for e in pool))
        self.total = self.cumulative[-1] if self.cumulative else 0.0
        self.inv_weight = [1.0 / e.weight if e.weight > 0.0 else float("inf") for e in pool]
        self.flat = {e.key: flat_form(e.key) for e in pool}

    def sample(self, k: int, exclude: set[str], spoken_flat: set[str] = frozenset()) -> list[HotwordEntry]:
        """Sample up to k distinct entries whose key is not in ``exclude`` and whose ``flat_form`` is not
        in ``spoken_flat`` (see spoken_flat_forms)."""
        if k <= 0 or self.total <= 0.0:
            return []
        pool = self.pool
        if 2 * k >= len(pool):
            # Large fraction of the pool: weighted top-k by Efraimidis-Spirakis key u**(1/w).
            rand = self.rng.random
            inv = self.inv_weight
            flat = self.flat
            keyed = [
                (rand() ** inv[i], e)
                for i, e in enumerate(pool)
                if e.key not in exclude and flat[e.key] not in spoken_flat
            ]
            if k >= len(keyed):
                return [e for _, e in keyed]
            return [e for _, e in heapq.nlargest(k, keyed)]
        # Small fraction: batched weighted rejection via the C-level random.choices.
        chosen: list[HotwordEntry] = []
        seen: set[str] = set(exclude)
        choices = self.rng.choices
        cumulative = self.cumulative
        flat = self.flat
        while len(chosen) < k:
            need = k - len(chosen)
            for entry in choices(pool, cum_weights=cumulative, k=2 * need + 8):
                if entry.key in seen:
                    continue
                seen.add(entry.key)
                if flat[entry.key] in spoken_flat:
                    continue
                chosen.append(entry)
                if len(chosen) >= k:
                    break
        return chosen


def fast_shuffle(seq: list, rng: random.Random) -> None:
    """In-place Fisher-Yates using rng.random(), avoiding random.shuffle's per-step getrandbits
    (hot path: lists can hold hundreds of hotwords)."""
    rand = rng.random
    for i in range(len(seq) - 1, 0, -1):
        j = int(rand() * (i + 1))
        seq[i], seq[j] = seq[j], seq[i]


def weighted_sample_subset(entries: list[HotwordEntry], k: int, rng: random.Random) -> list[HotwordEntry]:
    """Weighted sampling without replacement from a small list (Efraimidis-Spirakis)."""
    if k <= 0:
        return []
    if k >= len(entries):
        return list(entries)
    keyed = [(rng.random() ** (1.0 / max(e.weight, 1e-9)), e) for e in entries]
    keyed.sort(key=lambda x: x[0], reverse=True)
    return [e for _, e in keyed[:k]]


def sample_list_size(rng: random.Random, lo: int, hi: int, dist: str, mean: float) -> int:
    """Sample the hotword-list size in [lo, hi].

    ``loguniform`` (default) spreads mass evenly across orders of magnitude; ``exponential`` and
    ``geometric`` concentrate on small lists with a decaying tail controlled by ``mean``;
    ``loguniform`` and ``uniform`` ignore ``mean``.
    """
    lo = max(1, lo)
    hi = max(lo, hi)
    if lo == hi:
        return lo
    if dist == "uniform":
        return rng.randint(lo, hi)
    if dist == "loguniform":
        value = int(math.exp(rng.uniform(math.log(lo), math.log(hi + 1))))
        return min(max(value, lo), hi)
    scale = max(mean - lo, 1e-9)
    if dist == "geometric":
        p = 1.0 / (scale + 1.0)
        offset = 0 if p >= 1.0 else int(math.log(1.0 - rng.random()) / math.log(1.0 - p))
    else:  # truncated exponential on [0, hi - lo]
        z = 1.0 - math.exp(-(hi - lo) / scale)
        offset = int(round(-scale * math.log(1.0 - rng.random() * z)))
    return min(max(lo + offset, lo), hi)


def sample_count_poisson(rng: random.Random, mean: float, lo: int, hi: int) -> int:
    """A Poisson(``mean``) draw clamped to [lo, hi] (Knuth's method: the means here are small)."""
    if hi <= lo:
        return lo
    limit, value, prod = math.exp(-mean), 0, rng.random()
    while prod > limit and value < hi:
        value += 1
        prod *= rng.random()
    return min(max(value, lo), hi)


# --------------------------------------------------------------------------------------
# Language identification (fastText) and prompt templates
# --------------------------------------------------------------------------------------
class LanguageIdentifier:
    """Thin wrapper over a fastText lid.176 model, robust to the numpy-2 predict wrapper."""

    def __init__(self, model_path: Path):
        import fasttext

        self.model = fasttext.load_model(str(model_path))

    def predict(self, text: str) -> str:
        pairs = self.predict_proba(text, 1)
        return pairs[0][0] if pairs else "unknown"

    def predict_proba(self, text: str, k: int = 5) -> list[tuple[str, float]]:
        """Top-``k`` (language, probability) pairs, most probable first."""
        text = " ".join(text.split())
        if not text:
            return []
        try:
            labels, probs = self.model.predict(text, k)
            pairs = [(lbl.replace("__label__", ""), float(p)) for lbl, p in zip(labels, probs, strict=False)]
        except Exception:
            # numpy-2 wrapper path: f.predict yields a list of (prob, "__label__xx") tuples.
            result = self.model.f.predict(text, k, 0.0, "strict")
            pairs = [(lbl.replace("__label__", ""), float(p)) for p, lbl in (result or [])]
        return pairs


def resolve_lid_model(args: argparse.Namespace) -> Path:
    """Find the fastText model from --lid-model, the environment, or known locations."""
    candidates: list[Path] = []
    if args.lid_model:
        candidates.append(Path(args.lid_model))
    env = os.environ.get("FASTTEXT_LID_MODEL")
    if env:
        candidates.append(Path(env))
    for name in ("lid.176.ftz", "lid.176.bin"):
        candidates.append(args.contexts_dir / name)
        candidates.append(Path(name))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "fastText language-ID model not found. Download lid.176.ftz (see the install comments "
        "at the top of this script) and pass --lid-model PATH or set FASTTEXT_LID_MODEL."
    )


def detect_majority_language(paths, langid: LanguageIdentifier, sample: int = 500) -> str:
    """Majority fastText-detected language over a sample of transcriptions (the audio language)."""
    counts: Counter[str] = Counter()
    for path in paths:
        for _, record in iter_jsonl(path):
            text = get_transcription(record)
            if text:
                counts[langid.predict(text)] += 1
            if sum(counts.values()) >= sample:
                break
        if sum(counts.values()) >= sample:
            break
    return counts.most_common(1)[0][0] if counts else "en"


def resolve_audio_lang(args: argparse.Namespace, langid, inputs) -> str:
    """The effective audio/transcription language: --audio-lang, or the majority detected one."""
    if args.audio_lang != "auto":
        return args.audio_lang
    if langid is None:
        try:
            langid = LanguageIdentifier(resolve_lid_model(args))
        except FileNotFoundError:
            return args.lang if args.lang != "auto" else "unknown"
    return detect_majority_language(inputs, langid)


def build_prompt_language_prior(paths, langid: LanguageIdentifier, template_langs, sample: int, alpha: float):
    """Empirical prior over the instruction (prompt) language, from top-1 fastText detections.

    fastText is unreliable on short instructions: "Transcris la parole" scores higher for Italian
    than French, yet the vast majority of prompts in a dataset are usually one language. Counting
    the top-1 label of each prompt (instance-weighted) gives a prior that later pulls such ambiguous
    prompts back to the corpus-majority language. Returns ``(prior, floor)`` where ``prior`` maps a
    language to its (Laplace-smoothed) probability and ``floor`` is the probability of a language not
    seen in the sample. Smoothing spans the observed languages and the supported template languages,
    so no supported language gets a zero prior.
    """
    counts: Counter[str] = Counter()
    seen = 0
    for path in paths:
        for _, record in iter_jsonl(path):
            idx = get_instruction_index(record)
            if idx is not None:
                instruction = record["conversations"][idx].get("value")
                if isinstance(instruction, str) and instruction.strip():
                    counts[langid.predict(instruction)] += 1
                    seen += 1
            if seen >= sample:
                break
        if seen >= sample:
            break
    langs = set(counts) | set(template_langs)
    if not langs:
        return {}, 1.0
    total = sum(counts.values()) + alpha * len(langs)
    prior = {lang: (counts.get(lang, 0) + alpha) / total for lang in langs}
    floor = alpha / total
    return prior, floor


def build_prompt_language_map(contexts_dir: Path) -> dict[str, str]:
    """Map each known ASR-context instruction to its language, from data/contexts/<LAN>_asr_contexts.json.

    Each file groups instructions by the probability that they belong to that language; the >= 0.5
    bucket (the "0.95" lists) holds the instructions authored *in* that language. Matching a prompt
    against this map gives an exact, reliable language, avoiding fastText misreads on short prompts.
    """
    mapping: dict[str, str] = {}
    for path in sorted(contexts_dir.glob("*_asr_contexts.json")):
        lang = path.name.split("_", 1)[0]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for category in data.values():
            if not isinstance(category, dict):
                continue
            for prob, instructions in category.items():
                try:
                    if float(prob) < 0.5:
                        continue
                except (TypeError, ValueError):
                    continue
                for instruction in instructions:
                    mapping.setdefault(" ".join(str(instruction).split()), lang)
    return mapping


SHORT_PROMPT_MAX_WORDS = 3


def normalize_short_prompt(text: str) -> str:
    """Lower-cased words of ``text`` without punctuation ("Transcris la parole :" -> "transcris la parole")."""
    return " ".join(re.sub(r"[^\w\s'’-]", " ", text.lower()).split())


def build_short_prompt_map(contexts_dir: Path) -> dict[str, str]:
    """Map each short base (<= SHORT_PROMPT_MAX_WORDS words) of data/contexts/compositional/<lang>.json to its
    language. A base sent alone ("Transcribeer.") is too short for fastText ("transcribeer" -> en), but is
    known exactly. A base shared by several languages ("Transcribe": en, es) is left out (fastText decides)."""
    langs_by_key: dict[str, set[str]] = defaultdict(set)
    for path in sorted((contexts_dir / "compositional").glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for entries in (data.get("bases") or {}).values():
            for entry in entries:
                for text in entry.values() if isinstance(entry, dict) else [entry]:
                    key = normalize_short_prompt(str(text))
                    if 0 < len(key.split()) <= SHORT_PROMPT_MAX_WORDS:
                        langs_by_key[key].add(path.stem)
    return {key: next(iter(langs)) for key, langs in langs_by_key.items() if len(langs) == 1}


def load_stopwords(contexts_dir: Path, lang: str) -> set[str]:
    """Lower-cased stopwords (function words) for ``lang`` from stopwords.json; empty if absent."""
    path = contexts_dir / "stopwords.json"
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    words = data.get(lang)
    return {w.lower() for w in words} if isinstance(words, list) else set()


def make_common_word_predicate(lang: str, zipf_threshold: float):
    """Return ``is_common(word) -> bool`` backed by wordfreq (word frequency across the whole
    language). A word is common when its Zipf frequency (1=rare .. 7=extremely frequent) is at least
    ``zipf_threshold``; this catches ordinary content words ("vrai", "façon") that a small corpus
    wrongly treats as rare and that a stopword list misses. wordfreq is required here (see the
    install note at the top of the file); install it or pass --no-exclude-common-words."""
    try:
        from wordfreq import zipf_frequency
    except ImportError as exc:
        raise RuntimeError(
            "--exclude-common-words needs the 'wordfreq' package (pip install wordfreq), or pass "
            "--no-exclude-common-words to disable common-word filtering. See the top-of-file install notes."
        ) from exc

    def is_common(word: str) -> bool:
        return zipf_frequency(word, lang) >= zipf_threshold

    return is_common


def load_anonymization_patterns(contexts_dir: Path, extra: list[str]) -> list[re.Pattern]:
    """Compile the default safe anonymisation regexes (anonymization_patterns.json) plus any given
    with --anonymization-pattern. These mark a transcription as anonymised (to be discarded)."""
    patterns: list[str] = []
    path = contexts_dir / "anonymization_patterns.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("patterns"), list):
            patterns.extend(data["patterns"])
    patterns.extend(extra or [])
    return [re.compile(p, re.UNICODE) for p in patterns]


class PromptLanguageResolver:
    """Detect a prompt's language, biased toward the corpus-majority language via a prior.

    Combines fastText's per-language probability with an empirical corpus prior as a Bayesian
    posterior ``p(lang|text) * prior[lang] ** strength`` over the top candidates, then takes the
    argmax. A confidently-detected foreign prompt still wins (its probability dwarfs the prior gap),
    but a short, ambiguous prompt is resolved toward the majority language. With an empty prior or a
    strength of 0 this is plain top-1 detection. Results are cached per distinct instruction.
    """

    def __init__(
        self,
        langid: LanguageIdentifier,
        prior: dict,
        floor: float,
        strength: float,
        topk: int = 7,
        template_lang: dict[str, str] | None = None,
        short_lang: dict[str, str] | None = None,
    ):
        self.langid = langid
        self.prior = prior or {}
        self.floor = floor
        self.strength = strength
        self.topk = topk
        self.template_lang = template_lang or {}  # exact instruction -> language (authoritative)
        self.short_lang = short_lang or {}  # normalized short compositional base -> language (authoritative)
        self._cache: dict[str, str] = {}
        self.raw_counts: Counter[str] = Counter()
        self.corrections: Counter[tuple[str, str]] = Counter()  # (raw top-1, chosen) -> instances
        self.n_template_hits = 0

    def detect(self, text: str) -> str:
        key = " ".join(text.split())
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        # Authoritative: the instruction is a known ASR-context template of a known language.
        templated = self.template_lang.get(key)
        if templated is None:
            short = normalize_short_prompt(key)
            if len(short.split()) <= SHORT_PROMPT_MAX_WORDS:
                templated = self.short_lang.get(short)
        if templated is not None:
            self.n_template_hits += 1
            self._cache[key] = templated
            return templated
        pairs = self.langid.predict_proba(key, self.topk)
        if not pairs:
            self._cache[key] = "unknown"
            return "unknown"
        raw = pairs[0][0]
        self.raw_counts[raw] += 1
        if not self.prior or self.strength <= 0:
            chosen = raw
        else:
            chosen = max(pairs, key=lambda lp: lp[1] * (self.prior.get(lp[0], self.floor) ** self.strength))[0]
            if chosen != raw:
                self.corrections[(raw, chosen)] += 1
        self._cache[key] = chosen
        return chosen


def load_templates(contexts_dir: Path) -> dict[str, list[str]]:
    """Load biasing_contexts.json as a {language: [label, ...]} dict."""
    path = contexts_dir / "biasing_contexts.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing hotword-label file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    templates = {k: v for k, v in data.items() if isinstance(v, list) and v}
    if "en" not in templates:
        raise ValueError(f"{path} must contain an 'en' entry (used as fallback).")
    return templates


def pick_template(lang: str, templates: dict[str, list[str]], rng: random.Random, english_prob: float) -> str:
    """Pick a label for ``lang``; sometimes use the English label for non-English prompts."""
    if lang != "en" and rng.random() < english_prob:
        use = "en"
    elif lang in templates:
        use = lang
    else:
        use = "en"
    return rng.choice(templates[use])


def format_hotword_prompt(hotwords: list[str], template: str, separator: str) -> str:
    joined = separator.join(hotwords)
    if "{hotwords}" in template:
        return template.replace("{hotwords}", joined)
    return f"{template} {joined}"


# --------------------------------------------------------------------------------------
# Per-record generation
# --------------------------------------------------------------------------------------
def present_surface(text: str, key: str, canonical: str) -> str:
    """Surface of the hotword's first occurrence in ``text`` (so the list matches the transcript).

    A sentence-initial capital is normalised toward the canonical casing (the only casing
    difference we allow: a normally lower-case word capitalised because it follows a dot).
    """
    seq = key.split(" ")
    n = len(seq)
    spans = list(iter_tokens(text))
    low = [s.lower() for s, _, _, _ in spans]
    for i in range(len(low) - n + 1):
        if low[i : i + n] == seq:
            surface = text[spans[i][1] : spans[i + n - 1][2]]
            # Normalise a sentence-initial capital only when the word is otherwise a normal
            # Capitalised word; never touch an all-caps or mixed-case form ("TOP" must stay "TOP").
            first = surface.split(" ", 1)[0]
            if spans[i][3] and canonical[:1].islower() and first[:1].isupper() and first[1:] == first[1:].lower():
                surface = surface[:1].lower() + surface[1:]
            return surface
    return canonical


def _choose_spelling(entry: HotwordEntry, spellings, rng: random.Random, respell_prob: float) -> str:
    """The spelling to list: canonical, or a random alternative spelling."""
    alts = spellings.get(entry.key)
    if respell_prob > 0 and alts and len(alts) > 1 and rng.random() < respell_prob:
        # Cheap uniform pick over alts[1:] without rng.choice's getrandbits loop (hot path).
        return alts[1 + int(rng.random() * (len(alts) - 1))]
    return alts[0] if alts else entry.surface


def _listed_surface(base: str, spelling: str, canonical: str) -> str:
    """How a chosen spelling is written in the list, given the word's transcript surface ``base``."""
    if spelling == canonical:
        return base  # list it exactly as spoken
    if spelling.lower() == canonical.lower():
        return spelling  # casing variant (same letters): verbatim
    return match_leading_case(base, spelling)  # orthographic respelling: sync leading case


def render_present(text, positives, spellings, rng, respell_prob):
    """Render the spoken (present) hotwords and the reference transcription *consistently*.

    Each transcript token gets a single chosen spelling, so a word and a multi-word expression that
    overlap always agree: if "Chirac" is respelled "Chirack", the entity "Jacques Chirac" is listed
    "Jacques Chirack" and the transcription reads "Jacques Chirack" too. A respelled form wins over a
    plain one, and a single word wins over a phrase on a shared token. Returns
    ``(new_text, listed_surfaces, used_spellings)`` with one listed surface per positive, in order.
    """
    spans = list(iter_tokens(text))
    low = [s.lower() for s, _, _, _ in spans]
    plan: dict[int, str] = {}  # token index -> surface to write
    prio: dict[int, tuple] = {}  # token index -> (is_respelled, is_single_word) priority
    placements: list[tuple] = []  # (first_index|None, n, fallback_surface)
    used: list[tuple[str, str, bool]] = []
    for entry in positives:
        seq = entry.key.split(" ")
        n = len(seq)
        matches = []
        i = 0
        while i <= len(low) - n:
            if low[i : i + n] == seq:
                matches.append(i)
                i += n
            else:
                i += 1
        spelling = _choose_spelling(entry, spellings, rng, respell_prob)
        used.append((entry.key, spelling, True))
        canonical = spellings.get(entry.key, [entry.surface])[0]
        if not matches:
            placements.append((None, n, spelling))
            continue
        base = present_surface(text, entry.key, entry.surface)
        parts = _listed_surface(base, spelling, canonical).split(" ")
        placements.append((matches[0], n, None))
        if len(parts) != n:
            continue  # defensive: respelling changed the token count, leave the transcript as is
        for start in matches:
            for t in range(n):
                ti = start + t
                target = parts[t]
                p = (target != spans[ti][0], n == 1)  # respelled beats plain; single word beats phrase
                if ti not in prio or p > prio[ti]:
                    prio[ti] = p
                    plan[ti] = target
    out: list[str] = []
    cursor = 0
    for i, (surf, st, en, _) in enumerate(spans):
        target = plan.get(i)
        if target is not None and target != surf:
            out.append(text[cursor:st])
            out.append(target)
            cursor = en
    out.append(text[cursor:])
    new_text = "".join(out)

    def render_span(first: int, n: int) -> str:
        # Rebuild from the plan, keeping the original gaps between tokens (space, apostrophe, hyphen)
        # so "Côte d'Azur" or "Saint-Sernin" are not flattened to spaces.
        pieces: list[str] = []
        for t in range(n):
            ti = first + t
            pieces.append(plan.get(ti, spans[ti][0]))
            if t < n - 1:
                pieces.append(text[spans[ti][2] : spans[ti + 1][1]])
        return "".join(pieces)

    listed_surfaces = [fallback if first is None else render_span(first, n) for first, n, fallback in placements]
    return new_text, listed_surfaces, used


def build_list_variant(
    present_keys: set[str],
    pool_size: int,
    pool_by_key: dict[str, HotwordEntry],
    sampler: WeightedSampler,
    rng: random.Random,
    args: argparse.Namespace,
    include_positive: bool,
    text: str,
    spellings,
    duration: float = 0.0,
    confusables: dict | None = None,
):
    """Return (shuffled or sorted surfaces, positives, distractors, transcription, used spellings,
    confusable pairs), or None.

    Listed hotwords may be respelled (--respell-prob for the spoken ones, --distractor-respell-prob
    for the distractors). When a *spoken* hotword is respelled, the
    returned transcription is rewritten to the same spelling (reference perturbation). When
    ``include_positive`` is False the list holds only distractors (a no-hotword variant).

    Up to --confusable-share of the distractors (at least one) are near-misses of a spoken word
    (``confusables``, see ConfusableIndex), the rest are drawn from the whole pool.
    """
    list_size = sample_list_size(rng, args.min_hotwords, args.max_hotwords, args.size_dist, args.size_mean)
    list_size = min(list_size, pool_size)
    if list_size <= 0:
        return None

    available = [pool_by_key[k] for k in present_keys]
    if include_positive and available:
        cap = min(len(available), args.max_positives, list_size)
        n_positive = 1 + sample_count_poisson(rng, duration / args.sec_per_positive, 0, cap - 1)
    else:
        n_positive = 0

    positives = weighted_sample_subset(available, n_positive, rng)
    positive_keys = {e.key for e in positives}
    n_distractor = list_size - len(positives)
    near: list[HotwordEntry] = []
    pairs: list[tuple[str, str]] = []
    spoken_flat = spoken_flat_forms(text)
    if confusables and n_distractor > 0 and args.confusable_share > 0:
        # A near-miss of a spoken hotword would make the audio ambiguous between two listed terms.
        options = [
            entry
            for key, (entry, spoken) in confusables.items()
            if key not in positive_keys
            and not any(spoken in pk or pk in spoken for pk in positive_keys)
            and flat_form(key) not in spoken_flat
        ]
        n_near = min(len(options), n_distractor, max(1, round(args.confusable_share * n_distractor)))
        near = weighted_sample_subset(options, n_near, rng)
        pairs = [(confusables[e.key][1], e.key) for e in near]
    near_keys = {e.key for e in near}
    distractors = near + sampler.sample(
        n_distractor - len(near), exclude=present_keys | positive_keys | near_keys, spoken_flat=spoken_flat
    )

    # Present hotwords and the reference transcription, rendered consistently (see render_present).
    new_text, surfaces, used_spellings = render_present(text, positives, spellings, rng, args.respell_prob)
    for entry in distractors:
        spelling = _choose_spelling(entry, spellings, rng, args.distractor_respell_prob)
        if flat_form(spelling) in spoken_flat:  # respelled into a spoken word ("Senn" -> "Sen" for "s'en")
            spelling = _choose_spelling(entry, spellings, rng, 0.0)
        surfaces.append(spelling)
        used_spellings.append((entry.key, spelling, False))
    if not surfaces:
        return None
    if rng.random() < args.sorted_list_prob:
        surfaces.sort(key=str.casefold)  # real lists are often alphabetical: no position cue
    else:
        fast_shuffle(surfaces, rng)
    return surfaces, positives, distractors, new_text, used_spellings, pairs


def _run_segment(
    path: Path,
    out,
    pool: list[HotwordEntry],
    pool_by_key: dict[str, HotwordEntry],
    phrase_by_len: dict[int, set],
    templates: dict[str, list[str]],
    prompt_lang: PromptLanguageResolver | None,
    rng: random.Random,
    args: argparse.Namespace,
    force_no_positive: float,
    keep_noncandidate: float,
    spellings: dict,
    confusable_index: ConfusableIndex | None = None,
    line_start: int = 0,
    line_stop: int | None = None,
) -> _Stats:
    """Process the physical lines [line_start, line_stop) of ``path`` into the open handle ``out``.

    With the full range this is the whole file; a line range lets several processes split one file
    (see --jobs). Line indices are physical-line based, so contiguous ranges concatenate in order."""
    sampler = WeightedSampler(pool, rng)
    stats = _Stats()
    with path.open(encoding="utf-8") as f:
        for i, raw in enumerate(f):
            if i < line_start:
                continue
            if line_stop is not None and i >= line_stop:
                break
            line = raw.strip()
            if not line:
                continue
            record = json.loads(line)
            text = get_transcription(record)
            original_text = text
            if text is not None:
                text = clean_garbage(text, args.garbage_patterns)
            instr_idx = get_instruction_index(record)
            if text is None or instr_idx is None:
                stats.n_skipped += 1
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue
            if is_anonymized(text, args.anon_patterns):
                stats.n_anonymized += 1  # drop anonymised examples entirely (not written out)
                continue
            duration = sum(t.get("duration") or 0.0 for t in record["conversations"] if t.get("type") == "audio")
            if duration < args.min_duration:
                stats.n_short += 1  # a list for a word or two: not written out
                continue

            present_keys = present_pool_keys(text, pool_by_key, phrase_by_len)
            confusables = confusable_index.find(text, present_keys) if confusable_index is not None else {}
            instruction = record["conversations"][instr_idx]["value"]
            kv = is_prompt(instruction) or is_kv_legacy(instruction)
            lang = KV if kv else prompt_lang.detect(instruction) if prompt_lang is not None else args.lang
            if len(stats.lang_prompts[lang]) < 2000:
                stats.lang_prompts[lang].add(" ".join(instruction.split()))

            # In paired mode every utterance with a spoken candidate is emitted twice: once
            # with the candidate in the list, once with distractors only. Otherwise a single
            # line is emitted (positive kept with probability 1 - force_no_positive).
            if present_keys and args.paired:
                include_flags = [True, False]
            elif present_keys:
                include_flags = [rng.random() >= force_no_positive]
            else:
                # Pure-negative utterance (no spoken candidate): keep only a fraction, so the overall
                # positive share approaches --target-positive-ratio in paired mode.
                if args.paired and rng.random() >= keep_noncandidate:
                    stats.n_dropped_noncandidate += 1
                    continue
                include_flags = [False]

            for variant_index, include in enumerate(include_flags):
                result = build_list_variant(
                    present_keys, len(pool), pool_by_key, sampler, rng, args, include, text, spellings, duration,
                    confusables,
                )
                if result is None:
                    continue
                surfaces, positives, distractors, new_text, used_spellings, pairs = result
                if pairs:
                    stats.n_confusable_lines += 1
                    stats.n_confusables += len(pairs)
                    room = CONFUSABLE_EXAMPLES - len(stats.confusable_examples)
                    stats.confusable_examples.extend(pairs[: max(room, 0)])
                # A prompt that asks for lowercase wins over the list: a casing variant ("LIONEL") or a
                # cased phrase respelling ("dain Handy") stays in the list, the reference is lowercased.
                if new_text != text and asks_lowercase(instruction):
                    new_text = new_text.lower()
                rec = copy.deepcopy(record)
                if variant_index > 0 and rec.get("id") is not None:
                    rec["id"] = f"{rec['id']}{args.pair_suffix}"
                # Compare to the original transcription so garbage-stripping is persisted even when
                # no hotword was respelled (otherwise the cleaned text would be computed and dropped).
                if new_text != original_text:
                    set_transcription(rec, new_text)
                if is_prompt(instruction):         # transcribe_prompt.py: " <keywords> a, b"
                    prompt = keywords_line(args.hotword_separator.join(surfaces))
                else:
                    template = KV_KEYWORDS if kv else pick_template(lang, templates, rng, args.english_keyword_prob)
                    prompt = format_hotword_prompt(surfaces, template, args.hotword_separator)
                separator = "\n" if kv else args.instruction_separator
                rec["conversations"][instr_idx]["value"] = f"{instruction.rstrip()}{separator}{prompt}"

                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats.n_augmented += 1
                stats.list_sizes.append(len(surfaces))
                stats.lang_counts[lang] += 1
                for key, spelling, is_present in used_spellings:
                    if is_present:
                        stats.used_present[key] += 1
                        stats.present_spell[(key, spelling)] += 1
                    else:
                        stats.used_distractor[key] += 1
                        stats.absent_spell[(key, spelling)] += 1
                if not positives:
                    stats.n_hard_negative += 1
                if variant_index > 0:
                    stats.n_twins += 1
    return stats


# Read-only context shared with worker processes via fork (set before the pool is created, so the
# large pool / spellings / fastText model are inherited copy-on-write rather than pickled per task).
_PARALLEL_CTX: dict = {}


def _count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def subsample_inputs(inputs: list[Path], args: argparse.Namespace) -> tuple[list[Path], dict[Path, Path]]:
    """Draw args.max_input_lines lines at random over all ``inputs`` and copy them, in file order, to one
    temporary file per input (``.<stem>.subset.tmp`` next to its output, removed at exit). Returns the
    temporary paths and a map from each one to its original manifest; the inputs are returned unchanged
    (nothing copied) when they have at most args.max_input_lines lines in all."""
    counts = [_count_lines(p) for p in inputs]
    n_lines = sum(counts)
    if n_lines <= args.max_input_lines:
        return inputs, {p: p for p in inputs}
    chosen = random.Random(f"{args.seed}-subsample").sample(range(n_lines), args.max_input_lines)
    bounds = list(accumulate(counts))
    keep: list[set[int]] = [set() for _ in inputs]
    for g in chosen:
        k = bisect_left(bounds, g + 1)
        keep[k].add(g - (bounds[k - 1] if k else 0))
    subsets: list[Path] = []
    source_of: dict[Path, Path] = {}
    for path, lines in zip(inputs, keep):
        base_dir = args.output_dir if args.output_dir is not None else path.parent
        base_dir.mkdir(parents=True, exist_ok=True)
        subset = base_dir / f".{path.stem}.subset.tmp"
        atexit.register(subset.unlink, missing_ok=True)
        with path.open("rb") as src, subset.open("wb") as dst:
            for i, raw in enumerate(src):
                if i in lines:
                    dst.write(raw)
        subsets.append(subset)
        source_of[subset] = path
    print(f"--max-input-lines {args.max_input_lines}: {args.max_input_lines}/{n_lines} input lines drawn at random")
    return subsets, source_of


def _parallel_worker(task: tuple) -> tuple:
    """Process one contiguous line range into a part file; return (index, stats, template-lang counts)."""
    index, line_start, line_stop, part_path = task
    ctx = _PARALLEL_CTX
    args = ctx["args"]
    prompt_lang = ctx["prompt_lang"]
    rng = random.Random((args.seed, "segment", index))
    with open(part_path, "w", encoding="utf-8") as out:
        stats = _run_segment(
            ctx["path"], out, ctx["pool"], ctx["pool_by_key"], ctx["phrase_by_len"], ctx["templates"],
            prompt_lang, rng, args, ctx["force_no_positive"], ctx["keep_noncandidate"], ctx["spellings"],
            ctx["confusable_index"], line_start, line_stop,
        )
    n_template_hits = prompt_lang.n_template_hits if prompt_lang is not None else 0
    corrections = dict(prompt_lang.corrections) if prompt_lang is not None else {}
    return index, stats, n_template_hits, corrections


def process_file(
    path: Path,
    out_path: Path,
    pool: list[HotwordEntry],
    pool_by_key: dict[str, HotwordEntry],
    phrase_by_len: dict[int, set],
    templates: dict[str, list[str]],
    prompt_lang: PromptLanguageResolver | None,
    rng: random.Random,
    args: argparse.Namespace,
    force_no_positive: float,
    keep_noncandidate: float,
    spellings: dict,
    confusable_index: ConfusableIndex | None = None,
) -> _Stats:
    """Write the contextual-biasing manifest for a single input file (serially, or split over --jobs)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jobs = max(1, getattr(args, "jobs", 1))
    if jobs == 1:
        with out_path.open("w", encoding="utf-8") as out:
            return _run_segment(
                path, out, pool, pool_by_key, phrase_by_len, templates, prompt_lang, rng, args,
                force_no_positive, keep_noncandidate, spellings, confusable_index,
            )

    total_lines = _count_lines(path)
    jobs = max(1, min(jobs, total_lines))
    if jobs == 1:
        with out_path.open("w", encoding="utf-8") as out:
            return _run_segment(
                path, out, pool, pool_by_key, phrase_by_len, templates, prompt_lang, rng, args,
                force_no_positive, keep_noncandidate, spellings, confusable_index,
            )

    # Contiguous line ranges, one per worker; each writes an ordered part file.
    bounds = [round(i * total_lines / jobs) for i in range(jobs + 1)]
    part_paths = [out_path.with_name(f"{out_path.name}.part{i:03d}") for i in range(jobs)]
    tasks = [(i, bounds[i], bounds[i + 1], str(part_paths[i])) for i in range(jobs)]

    _PARALLEL_CTX.update(
        path=path, pool=pool, pool_by_key=pool_by_key, phrase_by_len=phrase_by_len, templates=templates,
        prompt_lang=prompt_lang, args=args, force_no_positive=force_no_positive,
        keep_noncandidate=keep_noncandidate, spellings=spellings, confusable_index=confusable_index,
    )
    results: dict[int, _Stats] = {}
    template_hits = 0
    corrections: Counter = Counter()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=jobs) as workers:
        for index, seg_stats, seg_hits, seg_corr in workers.imap_unordered(_parallel_worker, tasks):
            results[index] = seg_stats
            template_hits += seg_hits
            corrections.update(seg_corr)
    _PARALLEL_CTX.clear()

    # Concatenate the part files in order, then remove them.
    stats = _Stats()
    with out_path.open("wb") as out:
        for i in range(jobs):
            with part_paths[i].open("rb") as part:
                shutil.copyfileobj(part, out, length=1024 * 1024)
            part_paths[i].unlink()
            stats.merge(results[i])
    # Reflect the workers' template-match counts on the shared resolver (for the end-of-run report).
    if prompt_lang is not None:
        prompt_lang.n_template_hits = template_hits
        prompt_lang.corrections = corrections
    return stats


def spelling_label(stats, key: str, spelling: str) -> str:
    """A spelling followed by its (times listed as present, times listed as absent) counts."""
    return f"{spelling} ({stats.present_spell.get((key, spelling), 0)}, {stats.absent_spell.get((key, spelling), 0)})"


def write_readme(
    readme_path, in_path, out_path, args, command, derived, stats, pool_sorted, doc_freq, spellings
) -> None:
    """Write a human-readable report next to the generated manifest."""
    lines: list[str] = []
    lines.append("Contextual-biasing manifest - generation report")
    lines.append("=" * 48)
    lines.append(f"Generated : {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"Output    : {out_path.name}")
    lines.append(f"Input     : {in_path}")
    lines.append(f"Audio lang: {derived['audio_lang']}" + ("  (auto-detected)" if derived["audio_lang_auto"] else ""))
    lines.append(f"Common-word filter: {derived['common_word_filter']}")
    lines.append("")
    lines.append("Command line:")
    lines.append(f"  {command}")
    lines.append("")
    lines.append("Parameters (explicit values and defaults):")
    for key, value in sorted(vars(args).items()):
        if isinstance(value, list):
            value = [str(v) for v in value]
        elif isinstance(value, Path):
            value = str(value)
        lines.append(f"  {key} = {value!r}")
    lines.append("")
    lines.append("Derived (global, across all inputs):")
    lines.append(f"  rarity_cutoff_rank (most frequent words excluded from 'rare') = {derived['cutoff']}")
    lines.append(f"  hotword_pool_size = {derived['pool_size']}")
    lines.append(
        f"  single_words = {derived['n_words']} (proper_nouns {derived['n_proper']}, "
        f"acronyms {derived['n_acronym']}, both {derived['n_both']}, other_rare {derived['n_other']})"
    )
    lines.append(
        f"  phrases = {derived['n_phrase']} (entities {derived['n_entity']}, collocations {derived['n_colloc']})"
    )
    lines.append(f"  natural_no_hotword_rate = {derived['natural']:.4f}")
    lines.append(f"  forcing_probability = {derived['force']:.4f}")
    lines.append(f"  keep_noncandidate_probability = {derived['keep_noncandidate']:.4f}")
    lines.append("")
    lines.append("This file:")
    lines.append(
        f"  output_lines = {stats.n_augmented} (incl. {stats.n_twins} no-hotword twins), "
        f"unchanged_lines = {stats.n_skipped}, anonymized_dropped = {stats.n_anonymized}, "
        f"short_dropped = {stats.n_short} (< {args.min_duration} s)"
    )
    lines.append(
        f"  positive_ratio = {stats.positive_ratio:.4f} (target {args.target_positive_ratio}), "
        f"negative_ratio = {stats.hard_negative_ratio:.4f}"
    )
    if args.paired:
        lines.append(
            f"    (paired mode: each candidate utterance emits one positive + one no-hotword twin; "
            f"{stats.n_dropped_noncandidate} pure-negative non-candidate utterances dropped for balance)"
        )
    lines.append(f"  mean_list_size = {stats.mean_list_size:.2f}")
    n_lines = stats.n_augmented or 1
    lines.append(
        f"  confusable_lines = {stats.n_confusable_lines} ({stats.n_confusable_lines / n_lines:.1%} of the lines list "
        f"a near-miss of a spoken word), {stats.n_confusables} confusables listed"
    )
    if stats.confusable_examples:
        shown = ", ".join(f"{spoken} -> {listed}" for spoken, listed in stats.confusable_examples[:CONFUSABLE_EXAMPLES])
        lines.append(f"    examples (spoken -> listed): {shown}")
    lines.append("")
    lines.append("Prompt languages (auto = fastText detection, ratio over augmented lines):")
    total = sum(stats.lang_counts.values()) or 1
    for lang, count in stats.lang_counts.most_common():
        lines.append(f"  {lang:<8} {count / total:.4f}  ({count})")
    lines.append("")
    lines.append(f"Hotwords ({len(pool_sorted)} total), sorted by decreasing number of occurrences.")
    lines.append(
        "Columns: freq=transcriptions containing it; tag; occurrences=total times spoken in all "
        "transcriptions; target=times listed as a spoken hotword; distractor=times listed as an absent one; "
        "spellings=real spelling first, then generated alternatives. Each spelling is followed by "
        "(times listed as present in the transcript, times listed as absent)."
    )
    lines.append(f"  {'freq':>7}  {'tag':<6}  {'occurrences':>11}  {'target':>7}  {'distractor':>10}  spellings")
    for entry in pool_sorted:
        if entry.is_ngram:
            tag = "NE" if entry.ngram_kind == "entity" else "COL"
        elif entry.is_acronym:
            tag = "ACR"
        elif entry.is_proper_noun:
            tag = "PN"
        else:
            tag = "rare"
        df = doc_freq.get(entry.key, 0)
        target = stats.used_present.get(entry.key, 0)
        distractor = stats.used_distractor.get(entry.key, 0)
        forms = spellings.get(entry.key, [entry.surface])
        labels = [spelling_label(stats, entry.key, s) for s in forms]
        shown = labels[0] if len(labels) == 1 else f"{labels[0]}  ~  {', '.join(labels[1:])}"
        lines.append(f"  {df:>7}  {tag:<6}  {entry.freq:>11}  {target:>7}  {distractor:>10}  {shown}")

    lines.append("")
    lines.append("Prompt language detection (fastText) - distinct prompts per detected language (max 50 shown):")
    for lang, _ in stats.lang_counts.most_common():
        prompts = sorted(stats.lang_prompts.get(lang, set()))
        lines.append(f"  [{lang}] {len(prompts)} distinct prompt(s):")
        for prompt in prompts[:50]:
            lines.append(f"    - {prompt}")
        if len(prompts) > 50:
            lines.append("    ...")
    readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    default_contexts = Path(__file__).resolve().parent.parent / "contexts"
    parser = argparse.ArgumentParser(
        description="Append contextual-biasing hotword prompts to ASR manifests.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Input jsonl manifest(s).")
    parser.add_argument(
        "--contexts-dir", type=Path, default=default_contexts, help="Directory holding biasing_contexts.json."
    )
    parser.add_argument(
        "--lang",
        default="auto",
        help="Prompt language: 'auto' detects it from the instruction with fastText, or give a "
        "language code (e.g. fr, en) present in biasing_contexts.json to use it for every line.",
    )
    parser.add_argument(
        "--lid-model",
        default=None,
        help="Path to the fastText lid.176 model (.ftz/.bin), used only when --lang auto. See top-of-file comments.",
    )
    parser.add_argument(
        "--lang-prior",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When --lang auto, bias per-prompt detection toward the corpus-majority language "
        "(fastText misreads short prompts like 'Transcris la parole' as Italian). Use --no-lang-prior to disable.",
    )
    parser.add_argument(
        "--lang-prior-strength",
        type=float,
        default=1.0,
        help="Exponent on the corpus prior in the posterior p(lang|text) * prior[lang]**strength "
        "(0 disables; higher trusts the majority language more).",
    )
    parser.add_argument(
        "--lang-prior-sample",
        type=int,
        default=20000,
        help="How many instructions to sample when estimating the prompt-language prior.",
    )
    parser.add_argument(
        "--lang-prior-alpha",
        type=float,
        default=1.0,
        help="Laplace smoothing count for the prompt-language prior (keeps rare languages non-zero).",
    )
    parser.add_argument(
        "--english-keyword-prob",
        type=float,
        default=0.1,
        help="Probability of using the English label even when the instruction is in another language.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Where to write outputs (default: alongside each input)."
    )
    parser.add_argument(
        "--output-suffix", default="_contextual_biasing", help="Suffix inserted before the .jsonl extension."
    )

    # List composition.
    parser.add_argument(
        "--min-hotwords",
        type=int,
        default=5,
        help="Minimum hotword-list size (5: lists of 5-10 terms still cover the short-list use, and more mass "
        "goes to long lists).",
    )
    parser.add_argument(
        "--max-hotwords",
        type=int,
        default=3000,
        help="Maximum hotword-list size. With the default loguniform distribution over [--min-hotwords, this] "
        "this also sets the tail: about 36%% of lists are longer than 300 and 17%% longer than 1000 (mean ~470, "
        "median ~120). 3000 hotwords are about 10.5k (ar) to 20k (de) Luciole tokens; the training max_tokens "
        "(16384) drops longer examples (about 3.5%% of the German lists).",
    )
    parser.add_argument(
        "--size-dist",
        choices=["exponential", "geometric", "loguniform", "uniform"],
        default="loguniform",
        help="Distribution of the hotword-list size over [--min-hotwords, --max-hotwords]. 'loguniform' "
        "(default) spreads mass evenly across orders of magnitude, so the few-keyword, hundreds and "
        "thousands regimes are all represented; 'exponential'/'geometric' favour small lists (use "
        "--size-mean). Each list is capped at the dataset's hotword-pool size.",
    )
    parser.add_argument(
        "--size-mean", type=float, default=24.0, help="Mean hotword-list size for exponential/geometric only."
    )
    parser.add_argument(
        "--target-no-positive",
        type=float,
        default=0.5,
        help="Target (approximate) fraction of utterances with no spoken candidate hotword. The rarity "
        "cutoff is inferred to approach it; without --paired a forcing probability tops it up.",
    )
    parser.add_argument(
        "--target-positive-ratio",
        type=float,
        default=0.45,
        help="In --paired mode, target fraction of output lines that are positive (the spoken hotword is "
        "in the list). Each candidate utterance already yields one positive and one distractor-only twin "
        "(50/50); utterances with no candidate are pure negatives, so they are down-sampled to reach this "
        "ratio. If there are too few of them to reach it, the positive fraction stays between this and 0.5.",
    )
    parser.add_argument(
        "--paired",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit each utterance that has a spoken candidate twice: once with the candidate in the "
        "list and once with distractors only, so the model is not forced to rely on the hotwords.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Processes to split ONE input file across (default 1 = no within-file parallelism). The "
        "global hotword pool is built once and shared; only the per-utterance list generation is "
        "parallelised. The output has the same distribution as --jobs 1 but is not byte-identical "
        "(each chunk draws from its own RNG stream).",
    )
    parser.add_argument(
        "--pair-suffix", default="-nobias", help="Suffix appended to the id of the no-hotword twin in paired mode."
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=2.0,
        help="Audio segments shorter than this (seconds) are not written out: a list for a word or two.",
    )
    parser.add_argument(
        "--sec-per-positive",
        type=float,
        default=15.0,
        help="The number of spoken hotwords listed is 1 + a Poisson draw of mean audio duration / "
        "this value (2 on average for a 15 s segment), at most the spoken candidates of the utterance.",
    )
    parser.add_argument(
        "--max-positives", type=int, default=50, help="Maximum number of spoken hotwords listed per utterance."
    )
    parser.add_argument(
        "--sorted-list-prob",
        type=float,
        default=0.25,
        help="Probability a list is sorted alphabetically instead of shuffled (user lists are often "
        "sorted; the model must not favour the entries listed first).",
    )

    # Pool construction (single words).
    parser.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="Minimum corpus count for a word to be eligible (2 drops one-off typos/mis-transcriptions; "
        "use 1 for clean read speech where a name said once is a real target).",
    )
    parser.add_argument("--min-word-len", type=int, default=2, help="Minimum word length.")
    parser.add_argument(
        "--min-rare-word-len",
        type=int,
        default=3,
        help="Minimum length for a single-word hotword that is neither a proper noun nor an acronym. "
        "Shorter ordinary words and transcription fragments (e.g. 'na', 'pr', 'dé') are dropped; "
        "acronyms and proper nouns are kept regardless of length.",
    )
    parser.add_argument(
        "--max-docfreq-ratio",
        type=float,
        default=0.05,
        help="Exclude a single word from the pool when it occurs in more than this fraction of "
        "transcriptions (ubiquitous words like 'Monsieur'/'Commission' are not useful bias terms).",
    )
    parser.add_argument(
        "--exclude-common-words",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep ordinary common words and stopwords of the audio language out of the pool (unless "
        "they are proper nouns or acronyms). Uses stopwords.json; richer filtering needs wordfreq.",
    )
    parser.add_argument(
        "--common-word-zipf",
        type=float,
        default=4.5,
        help="A non-proper word at least this frequent (wordfreq Zipf, 1=rare..7=very frequent) in the "
        "audio language is treated as common and excluded. Proper nouns and acronyms are exempt.",
    )
    parser.add_argument(
        "--discard-anonymized",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop examples whose transcription carries an anonymisation marker (default patterns in "
        "anonymization_patterns.json, e.g. PFC 'Npers', so placeholders never become hotwords).",
    )
    parser.add_argument(
        "--anonymization-pattern",
        action="append",
        default=[],
        metavar="REGEX",
        help="Extra regex marking a transcription as anonymised (repeatable), added to the defaults.",
    )
    parser.add_argument(
        "--discard-garbage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strip recoverable transcription-noise spans in place (keeping the rest of the example), "
        f"collapsing the double space left behind. Default patterns: {DEFAULT_GARBAGE_PATTERNS} "
        "(PFC inline liaison codes). Unlike --discard-anonymized this edits, it does not drop.",
    )
    parser.add_argument(
        "--garbage-pattern",
        action="append",
        default=[],
        metavar="REGEX",
        help="Extra regex of a garbage span to strip from transcriptions (repeatable), added to the "
        "defaults. Use word boundaries (e.g. '\\bonze nVN\\b').",
    )
    parser.add_argument(
        "--filter-disfluencies",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop likely disfluency fragments (a token that is mostly a strict prefix of the next token).",
    )
    parser.add_argument(
        "--disfluency-ratio",
        type=float,
        default=0.5,
        help="A word is a disfluency when this share of its occurrences precede a longer token starting with it.",
    )
    parser.add_argument(
        "--entity-case-ratio",
        type=float,
        default=0.1,
        help="Min share of an entity phrase's occurrences written with a capital past its first letter; "
        "below it the phrase is an everyday expression caught in all-caps text (\"PARCE QUE\") and is dropped.",
    )
    parser.add_argument(
        "--proper-ratio",
        type=float,
        default=0.5,
        help="Min share of capitalised non-sentence-start occurrences for a proper noun.",
    )
    parser.add_argument(
        "--proper-noun-boost", type=float, default=2.0, help="Sampling-weight multiplier for proper nouns."
    )
    parser.add_argument("--acronym-boost", type=float, default=3.0, help="Sampling-weight multiplier for acronyms.")

    # Multi-word expressions.
    parser.add_argument(
        "--ngrams",
        choices=["none", "entity", "all"],
        default="all",
        help="Multi-word hotwords: none, entity phrases only, or entity phrases + collocations.",
    )
    parser.add_argument("--ngram-max-n", type=int, default=4, help="Maximum entity-phrase length in tokens.")
    parser.add_argument("--ngram-min-count", type=int, default=3, help="Minimum corpus count for a collocation.")
    parser.add_argument("--ngram-min-pmi", type=float, default=7.0, help="Minimum PMI (bits) for a collocation.")
    parser.add_argument("--ngram-boost", type=float, default=2.5, help="Sampling-weight multiplier for phrases.")

    # Pronunciation-preserving respelling of hotwords (Huang et al., Interspeech 2024).
    parser.add_argument(
        "--respell-prob",
        type=float,
        default=0.3,
        help="Probability a spoken listed hotword (that has alternatives) is written with a "
        "similar-sounding alternative spelling (0 disables it). The reference transcription is "
        "rewritten to the same spelling, so the model copies the list rather than the usual spelling.",
    )
    parser.add_argument(
        "--distractor-respell-prob",
        type=float,
        default=0.3,
        help="Same for a distractor (a listed hotword that is not spoken).",
    )
    parser.add_argument(
        "--confusable-share",
        type=float,
        default=0.10,
        help="Up to this share of the distractors (at least one) are pool hotwords written almost like a "
        "spoken word (1 edit, 2 from 8 letters), when the line has any; the reference keeps the spoken word, "
        "so the model learns not to swap a word for a listed term that merely sounds like it. 0 disables it.",
    )
    parser.add_argument(
        "--respell-method",
        choices=["g2p", "rules"],
        default="rules",
        help="rules: hand-written letter substitutions (data/contexts/respell_rules.json); g2p: "
        "data-driven phoneme model (Epitran), mixed 50/50 with the rules. Epitran misaligns silent "
        "letters (Europeo -> Ehuropeo), hence the rules default.",
    )
    parser.add_argument(
        "--audio-lang",
        default="auto",
        help="Language of the audio/transcription (selects respelling rules); 'auto' detects the "
        "majority transcription language with fastText. Distinct from the prompt language --lang.",
    )
    parser.add_argument(
        "--respell-max-variants", type=int, default=8, help="Max alternative spellings generated per hotword."
    )

    # Formatting.
    parser.add_argument("--hotword-separator", default=", ", help="Separator between hotwords.")
    parser.add_argument(
        "--instruction-separator", default="\n\n", help="Separator between the instruction and the hotword prompt."
    )
    parser.add_argument(
        "--max-input-lines",
        type=int,
        default=1_000_000,
        help="Read only this many input lines (over all inputs), drawn at random, for speed: the hotword lexicon "
        "and the output are built from them alone, in file order. The output can have more lines (paired "
        "twins) or fewer. 0 reads every line.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    command = "python " + " ".join(sys.argv)

    inputs = list(args.inputs)
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"Input manifest not found: {p}")

    # --max-input-lines: copy a random subset of the input lines (over all inputs, in file order) to
    # temporary files in one read, so every later pass reads only them. Outputs and READMEs keep the
    # original names; ``source_of`` maps each pass input back to its original manifest.
    source_of: dict[Path, Path] = {p: p for p in inputs}
    if args.max_input_lines:
        inputs, source_of = subsample_inputs(inputs, args)

    templates = load_templates(args.contexts_dir)
    # Compiled anonymisation markers (used from the first scan on, so markers never enter the pool).
    args.anon_patterns = (
        load_anonymization_patterns(args.contexts_dir, args.anonymization_pattern) if args.discard_anonymized else []
    )
    # Compiled garbage spans to strip in place (applied from the first scan on, so the stripped text
    # is what feeds both candidate extraction and the written transcription).
    args.garbage_patterns = (
        [re.compile(p) for p in DEFAULT_GARBAGE_PATTERNS + args.garbage_pattern] if args.discard_garbage else []
    )
    if args.lang == "auto":
        langid = LanguageIdentifier(resolve_lid_model(args))
    else:
        if args.lang not in templates:
            raise ValueError(f"--lang '{args.lang}' has no labels in biasing_contexts.json ({sorted(templates)}).")
        langid = None

    # Per-prompt language detection: an exact match against the known ASR-context templates is
    # authoritative; otherwise fastText biased toward the corpus-majority language (prior).
    prompt_lang: PromptLanguageResolver | None = None
    template_lang = build_prompt_language_map(args.contexts_dir)
    if langid is not None:
        if args.lang_prior:
            prior, floor = build_prompt_language_prior(
                inputs, langid, templates.keys(), args.lang_prior_sample, args.lang_prior_alpha
            )
        else:
            prior, floor = {}, 1.0
        prompt_lang = PromptLanguageResolver(
            langid, prior, floor, args.lang_prior_strength, template_lang=template_lang,
            short_lang=build_short_prompt_map(args.contexts_dir),
        )

    # Pass 1: single-word statistics and named-entity phrases.
    print(f"Scanning {len(inputs)} manifest(s)...")
    scanned = scan_corpus(inputs, args)
    (
        freq,
        n_nonstart,
        n_nonstart_cap,
        n_acronym,
        surfaces,
        nonstart_surfaces,
        doc_freq,
        repair,
        entity_freq,
        entity_surf,
    ) = scanned
    if not freq:
        raise RuntimeError("No eligible words found in the inputs.")
    ranked = [k for k, _ in freq.most_common()]
    rank_of = {k: i for i, k in enumerate(ranked)}
    total_tokens = sum(freq.values())
    # Effective audio/transcription language (used for German handling, respelling, and the README).
    audio_lang = resolve_audio_lang(args, langid, inputs)
    # Common-word filtering resources for the audio language (items: keep common words/stopwords out).
    stopwords = load_stopwords(args.contexts_dir, audio_lang) if args.exclude_common_words else set()
    is_common = make_common_word_predicate(audio_lang, args.common_word_zipf) if args.exclude_common_words else None
    classification, proper_or_acronym = classify_keys(
        freq, n_nonstart, n_nonstart_cap, n_acronym, surfaces, audio_lang, args
    )

    # Drop likely disfluency fragments: tokens that are mostly a strict prefix of the next
    # token ("ain" before "ainsi", a stutter), kept out of the pool and of coverage.
    disfluency_keys: set[str] = set()
    if args.filter_disfluencies:
        disfluency_keys = {k for k, c in freq.items() if repair[k] / c >= args.disfluency_ratio}
        disfluency_keys |= prefix_disfluency_keys(freq)
        disfluency_keys |= {k for k in freq if is_hyphen_stutter(k)}  # "au-au", "nord-amé-nord-..."
    # Fillers and glued annotation markers are never good hotwords, independent of --filter-disfluencies.
    disfluency_keys |= {k for k in freq if k in FILLERS}
    disfluency_keys |= {k for k in freq if is_annotation_artifact(choose_surface(nonstart_surfaces[k], surfaces[k]))}
    proper_or_acronym -= disfluency_keys
    eligible_keys = {k for k, c in freq.items() if c >= args.min_count and k not in disfluency_keys}

    # Entity phrases: trim function words at their edges when written lower-case ("en France" -> "France",
    # "the United States" -> "United States", but "Le Havre" stays), then keep only phrases written with
    # capitals in most of their occurrences: a few all-caps captions ("PARCE QUE") otherwise turn everyday
    # phrases into entities.
    entity_by_len: dict[int, set] = defaultdict(set)
    for key in entity_freq:
        entity_by_len[len(key)].add(key)
    entity_counts: tuple = (Counter(), Counter(), {})
    if entity_by_len and args.ngrams != "none":
        edge_stopwords = edge_function_words(args.contexts_dir, audio_lang)
        entity_counts = count_phrase_frequencies(inputs, entity_by_len, args.anon_patterns, args.garbage_patterns)
        n_trimmed = n_trim_dropped = 0
        new_keys: set[tuple] = set()
        for key in list(entity_freq):
            occurrences = entity_counts[2].get(" ".join(key), Counter())
            lo, hi = trim_edge_stopwords(key, occurrences, edge_stopwords)
            if (lo, hi) == (0, len(key)):
                continue
            n_trimmed += 1
            count, surfs = entity_freq.pop(key), entity_surf.pop(key, Counter())
            entity_by_len[len(key)].discard(key)
            new = key[lo:hi]
            if len(new) < 2 or new in entity_freq:
                n_trim_dropped += 1  # a single word is left to the word pool; a duplicate merges
                if new in entity_freq:
                    entity_freq[new] += count
                continue
            entity_freq[new] += count
            for surf, c in surfs.items():
                entity_surf[new][slice_surface(surf, lo, hi)] += c
            entity_by_len[len(new)].add(new)
            new_keys.add(new)
        if new_keys:
            by_len: dict[int, set] = defaultdict(set)
            for key in new_keys:
                by_len[len(key)].add(key)
            extra = count_phrase_frequencies(inputs, by_len, args.anon_patterns, args.garbage_patterns)
            entity_counts[0].update(extra[0])
            entity_counts[1].update(extra[1])
            entity_counts[2].update(extra[2])
        print(
            f"  entities: {n_trimmed} trimmed of lower-case edge function words "
            f"({n_trim_dropped} then dropped as a single word or a duplicate)"
        )
        case_dropped = [
            key for key in entity_freq if cased_share(entity_counts[2].get(" ".join(key), Counter())) < args.entity_case_ratio
        ]
        for key in case_dropped:
            del entity_freq[key]
            entity_by_len[len(key)].discard(key)
        print(
            f"  entities: {len(case_dropped)} dropped, mostly written lower-case (--entity-case-ratio "
            f"{args.entity_case_ratio}): " + ", ".join(" ".join(k) for k in sorted(case_dropped, key=lambda k: -entity_counts[0].get(" ".join(k), 0))[:15])
        )

    # Pass 2: infer the rarity cutoff that approaches the target no-hotword rate.
    n_total, pnless_rmax = collect_empty_stats(
        inputs, proper_or_acronym, rank_of, eligible_keys, entity_by_len, args.anon_patterns, args.garbage_patterns
    )
    target = args.target_no_positive
    cutoff, natural_rate = choose_cutoff(pnless_rmax, n_total, target)
    force_no_positive = 0.0 if natural_rate >= target else (target - natural_rate) / (1.0 - natural_rate)
    force_no_positive = min(max(force_no_positive, 0.0), 1.0)

    # Paired-mode balance: each candidate utterance emits one positive + one distractor-only negative
    # (50/50), and each non-candidate utterance (fraction ``natural_rate``) is a pure negative. Keep
    # only a fraction of the latter so the overall positive share approaches --target-positive-ratio.
    t = args.target_positive_ratio
    if natural_rate <= 0.0 or t <= 0.0:
        keep_noncandidate = 1.0
    else:
        keep_noncandidate = ((1.0 - natural_rate) / natural_rate) * (1.0 / t - 2.0)
    keep_noncandidate = min(max(keep_noncandidate, 0.0), 1.0)

    # Build the pool: single words (+ entity phrases + collocations).
    word_pool = build_word_pool(
        freq,
        surfaces,
        nonstart_surfaces,
        classification,
        rank_of,
        cutoff,
        total_tokens,
        disfluency_keys,
        args,
        doc_freq=doc_freq,
        n_docs=n_total,
        stopwords=stopwords,
        is_common=is_common,
    )
    word_pool_keys = {e.key for e in word_pool}
    entity_pool = build_entity_pool(entity_freq, entity_surf, total_tokens, args) if args.ngrams != "none" else []
    colloc_pool = (
        extract_collocations(inputs, freq, word_pool_keys, proper_or_acronym, set(entity_freq), total_tokens, args)
        if args.ngrams == "all"
        else []
    )
    if colloc_pool:
        colloc_pool, n_colloc_trimmed = trim_collocations(
            colloc_pool, word_pool_keys, set(" ".join(k) for k in entity_freq), edge_function_words(args.contexts_dir, audio_lang)
        )
        print(f"  collocations: {n_colloc_trimmed} trimmed of edge function words")
    pool = word_pool + entity_pool + colloc_pool
    if not pool:
        raise RuntimeError("Empty hotword pool.")
    pool_by_key = {e.key: e for e in pool}
    phrase_by_len: dict[int, set] = defaultdict(set)
    for entry in entity_pool + colloc_pool:
        tokens = tuple(entry.key.split(" "))
        phrase_by_len[len(tokens)].add(tokens)
    phrase_doc_freq: Counter = Counter()
    if phrase_by_len:
        # Entity phrases were already counted above; count the collocations only.
        colloc_by_len: dict[int, set] = defaultdict(set)
        for entry in colloc_pool:
            colloc_by_len[len(entry.key.split(" "))].add(tuple(entry.key.split(" ")))
        phrase_freq, phrase_doc_freq, phrase_surfaces = (
            count_phrase_frequencies(inputs, colloc_by_len, args.anon_patterns, args.garbage_patterns)
            if colloc_by_len
            else (Counter(), Counter(), {})
        )
        entity_keys = {e.key for e in entity_pool}  # counts of dropped entities must not add to a collocation's
        phrase_freq.update({k: v for k, v in entity_counts[0].items() if k in entity_keys})
        phrase_doc_freq.update({k: v for k, v in entity_counts[1].items() if k in entity_keys})
        phrase_surfaces = {**{k: v for k, v in entity_counts[2].items() if k in entity_keys}, **phrase_surfaces}
        for entry in entity_pool + colloc_pool:
            entry.freq = phrase_freq.get(entry.key, entry.freq)
            if entry.key in phrase_surfaces:  # canonical spelling = most common actual casing
                entry.surface = phrase_surfaces[entry.key].most_common(1)[0][0]
            idf = math.log((total_tokens + 1.0) / (entry.freq + 1.0)) + 1e-3
            entry.weight = idf * args.ngram_boost
    # Document frequency (number of transcriptions containing it) for the README.
    doc_freq_display = {e.key: doc_freq.get(e.key, 0) for e in word_pool}
    doc_freq_display.update({e.key: phrase_doc_freq.get(e.key, 0) for e in entity_pool + colloc_pool})
    pool_sorted = sorted(pool, key=lambda e: (-e.freq, e.surface))

    # Pre-generate alternative spellings for every hotword (canonical first).
    spellings = {e.key: [e.surface] for e in pool}
    if args.respell_prob > 0 or args.distractor_respell_prob > 0:
        corpus_words = [e.surface for e in pool]
        corpus_words += ranked[: max(0, 3000 - len(corpus_words))]
        engine = RespellEngine(
            args.respell_method, audio_lang, rng, corpus_words, args.contexts_dir, stopwords=stopwords
        )
        for entry in pool:
            variants = engine.variants(entry.surface, args.respell_max_variants)
            if variants:
                spellings[entry.key] = [entry.surface, *variants]
        n_with_variants = sum(1 for v in spellings.values() if len(v) > 1)
        print(
            f"  respelling: method {engine.method} (requested {args.respell_method}), audio_lang {audio_lang}, "
            f"prob {args.respell_prob} spoken / {args.distractor_respell_prob} distractors; "
            f"{n_with_variants}/{len(pool)} hotwords got variants"
        )

    confusable_index = None
    if args.confusable_share > 0:
        confusable_index = ConfusableIndex(pool, spellings, stopwords or load_stopwords(args.contexts_dir, audio_lang),
                                           args.ngram_max_n, audio_lang)
        print(f"  confusables: {len(confusable_index.index)} index keys over {len(pool)} hotwords")

    n_proper = sum(e.is_proper_noun for e in word_pool)
    n_acr = sum(e.is_acronym for e in word_pool)
    n_both = sum(1 for e in word_pool if e.is_proper_noun and e.is_acronym)
    n_other = sum(1 for e in word_pool if not e.is_proper_noun and not e.is_acronym)
    derived = {
        "cutoff": cutoff,
        "pool_size": len(pool),
        "n_words": len(word_pool),
        "n_proper": n_proper,
        "n_acronym": n_acr,
        "n_both": n_both,  # counted in both n_proper and n_acronym (a capitalised acronym)
        "n_other": n_other,
        "n_phrase": len(entity_pool) + len(colloc_pool),
        "n_entity": len(entity_pool),
        "n_colloc": len(colloc_pool),
        "natural": natural_rate,
        "force": force_no_positive,
        "keep_noncandidate": keep_noncandidate,
        "audio_lang": audio_lang,
        "audio_lang_auto": args.audio_lang == "auto",
        "lang_prior": prompt_lang.prior if prompt_lang is not None else {},
        "common_word_filter": "wordfreq" if is_common is not None else ("stopwords" if stopwords else "off"),
    }

    print(
        f"  pool: {len(pool)} ({len(word_pool)} words [{n_proper} PN, {n_acr} ACR], "
        f"{len(entity_pool)} entity, {len(colloc_pool)} colloc); {len(disfluency_keys)} disfluencies dropped"
    )
    mode = "paired (candidate utterances emitted with + without their hotword)" if args.paired else "single-line"
    print(
        f"  rarity cutoff: top {cutoff} words excluded | natural no-hotword rate {natural_rate:.1%} "
        f"| target {target:.1%} | mode: {mode}"
    )

    total_augmented = 0
    total_hard_negative = 0
    for path in inputs:
        source = source_of[path]
        base_dir = args.output_dir if args.output_dir is not None else source.parent
        out_path = base_dir / f"{source.stem}{args.output_suffix}.jsonl"
        readme_path = out_path.with_name(f"{out_path.stem}_README.txt")

        stats = process_file(
            path,
            out_path,
            pool,
            pool_by_key,
            phrase_by_len,
            templates,
            prompt_lang,
            rng,
            args,
            force_no_positive,
            keep_noncandidate,
            spellings,
            confusable_index,
        )
        write_readme(
            readme_path, source, out_path, args, command, derived, stats, pool_sorted, doc_freq_display, spellings
        )
        total_augmented += stats.n_augmented
        total_hard_negative += stats.n_hard_negative
        anon = f", {stats.n_anonymized} anonymized dropped" if stats.n_anonymized else ""
        anon += f", {stats.n_short} under {args.min_duration} s dropped" if stats.n_short else ""
        print(
            f"{path.name} -> {out_path.name} (+ {readme_path.name}): "
            f"{stats.n_augmented} output lines ({stats.n_twins} twins), {stats.n_skipped} unchanged{anon} | "
            f"no-hotword {stats.n_hard_negative} ({stats.hard_negative_ratio:.1%}), "
            f"mean list size {stats.mean_list_size:.1f} | "
            f"confusables in {stats.n_confusable_lines / max(stats.n_augmented, 1):.1%} of the lines"
        )

    overall_pos = (total_augmented - total_hard_negative) / total_augmented if total_augmented else 0.0
    print(
        f"Positive ratio: {total_augmented - total_hard_negative}/{total_augmented} ({overall_pos:.1%}), "
        f"target {args.target_positive_ratio:.1%}"
    )
    if prompt_lang is not None:
        print(
            f"Prompt language: {prompt_lang.n_template_hits} exact template matches"
            + (" (fastText for the rest)" if prompt_lang.n_template_hits else "")
        )
    if prompt_lang is not None and prompt_lang.corrections:
        n_corr = sum(prompt_lang.corrections.values())
        detail = ", ".join(f"{raw}->{chosen} x{c}" for (raw, chosen), c in prompt_lang.corrections.most_common(8))
        print(f"Prompt-language prior reassigned {n_corr} prompt(s): {detail}")


if __name__ == "__main__":
    main()
