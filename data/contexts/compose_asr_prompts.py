"""Compose ASR prompts from compositional instruction files (data/contexts/compositional/<lang>.json).

A prompt is a transcription request (a base) that states each requested constraint:
  language      explicit (transcribe in French) or source (in the original language)
  nocasepunc    lowercase without punctuation (yes), cased and punctuated (no) or lowercase with
                punctuation (lowercase)
  events        keep (yes) or drop (no) the [tags] of non-speech events
  disfluencies  keep (yes) or drop (no) the hesitations (euh, hmm)
  numbers       numbers in digits (digits) or in words (words: also what an unset numbers means to
                clean_asr.py's data)
  language_tags the spoken language as a tag before the text (yes: "<fr> Bonjour <en> Hello", a tag at
                each language change) or no tags (no); it is the language of the audio, not of the text
An unset constraint is not mentioned: the base alone is a plain transcription request.

There is one file per instruction language, for audio of any language: the instruction language
is drawn per prompt (`instruction_languages`): key-value (kv.json, kv_prompts.py) for `kv_fraction` of the
prompts, else the audio's but for `foreign_fraction` of them, shared equally between each of the `favored_languages` and the group of all the other
files (fr audio: en 1/2, others 1/2; it audio: en, fr, others 1/3 each). The language is mentioned
as `language_mention` says in the audio's language (mostly not), as `foreign_language_mention` says
in another one (half of the time): a prompt that names no language asks for the language of the
audio, even in another language (only a translation prompt without a target means the language of
the instruction, and it always says "translate").

The constraints come in random order, in one of these formats (`formats`):
  fused      Transcris l'audio en minuscules et sans ponctuation, sans les hésitations comme « euh ».
  sentences  Transcris l'audio. Écris tout en minuscules, sans ponctuation. Sans les hésitations.
  lines      the same, one sentence per line
  bullets    Transcris l'audio :
             - en minuscules et sans ponctuation
             - sans les hésitations

The key-value prompts are an instruction language of their own (`kv`, kv_fraction): their rules
are in kv.json, composed and parsed by kv_prompts.py (`Task: transcribe`, `Language: auto`, one line
per constraint). KV_ONLY_VALUES have no natural-language phrase: kv prompts only.

An instruction file has:
  bases       the requests, by kind (imperative, question, noun: optional), with no constraint nor language
  axes        per constraint value, its two forms: clause (fits in a sentence: "en minuscules")
              and sentence (stands alone)
  examples    per axis, what {ex} is replaced with (1-3 of them, joined with `or`); for the
              disfluencies, the `hesitations` of the audio language, written as `quotes` says ("« {} »")
  language_names  what {lang} is replaced with: the audio language, in the file's language
  registers   optional: an entry is then a string (any register) or {register: text} (tu / vous);
              the base is drawn among all the bases, its register (drawn when it has none) is the
              prompt's and only the entries of that register are used
  question_mark, colon, comma, and, or, bullets: the punctuation and words of the layouts
  attached    optional: the words of `and` / `or` written against the next word (Arabic و)
  serial_comma  optional, default true: false never puts a comma before the last `and` / `or`
              (German: no comma before "und" / "oder" in a list)

Usage:
    python data/contexts/compose_asr_prompts.py --nocasepunc yes --events yes -n 10
    python data/contexts/compose_asr_prompts.py --instruction-language en --all -n 3
"""
import argparse
import itertools
import json
import os
import random
import re

import kv_prompts
from kv_prompts import FRACTION as KV_FRACTION, KV, is_kv, with_kv


AXES = {"language": ("explicit", "source"), "nocasepunc": ("yes", "no", "lowercase"), "events": ("yes", "no"),
        "disfluencies": ("yes", "no"), "numbers": ("digits", "words"), "language_tags": ("yes", "no")}
FORMATS = {"fused": 0.35, "sentences": 0.3, "lines": 0.175, "bullets": 0.175}
LANGUAGE_MENTION = {"none": 0.8, "explicit": 0.1, "source": 0.1}
FOREIGN_LANGUAGE_MENTION = {"none": 0.5, "explicit": 0.25, "source": 0.25}   # instruction not in the audio's language
FORMS = ("clause", "sentence")
MIN_PER_REGISTER = 2       # in a list with tu / vous entries, at least this many of each
# the base kinds each format can start with: a question cannot end in a colon
BASE_KINDS = {"fused": ("imperative", "question", "noun"), "sentences": ("imperative", "question", "noun"),
              "lines": ("imperative", "question", "noun"), "bullets": ("imperative", "noun")}
DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compositional")
PROMPT_LANGS = sorted(f[:-5] for f in os.listdir(DEFAULT_DIR) if f.endswith(".json"))
PARSE_PUNCT = ".,;:?!¿¡،؟؛"   # separators between the constraints, for PromptParser
KV_ONLY_VALUES = {"nocasepunc": ("nopunct",)}   # no natural-language phrase: kv prompts only
KV_AXES = ("nocasepunc", "events", "disfluencies", "numbers", "language_tags", "language")


def weighted(rng, weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def capitalize(text):
    return text[:1].upper() + text[1:]


def in_register(entries, register):
    """The entries usable in `register`: the strings, and the {register: text} of that register."""
    return [e for e in entries if isinstance(e, str) or register in e]


def join_words(items, conj, comma=",", attached=False, serial=True):
    """'a', 'a et b', 'a, b et c'; 'a, b, et c' when c or b has its own conj or b a comma ('sans
    ponctuation et en minuscules, et en notant...', '..., et en minuscules et sans ponctuation',
    'en signalant les sons, par exemple [noise], et en laissant...'), unless `serial` is false.
    `attached`: 'a وb'."""
    if len(items) == 1:
        return items[0]
    word = f" {conj}" if attached else f" {conj} "
    nested = word in items[-2] or word in items[-1] or comma in items[-2]
    sep = f"{comma}{word}" if serial and nested else word
    return f"{f'{comma} '.join(items[:-1])}{sep}{items[-1]}"


def join_in(lang, items, word):
    """join_words with the `word` (and, or) and the punctuation of the instruction file `lang`."""
    return join_words(items, lang[word], lang.get("comma", ","), word in lang.get("attached", []),
                      lang.get("serial_comma", True))


class PromptComposer:
    """Prompts for audio in `audio_language`, written in the `instruction_languages`
    ({language: weight}, default: the audio's only); `compose` gives one prompt.
    hesitations: the hesitations of the audio language (["euh", "hmm"]), the examples of the
    disfluencies (clean_asr.py takes them from the `hesitations` of conf/rules.yaml)."""

    def __init__(self, directory, audio_language, hesitations, foreign_fraction=0.05, favored_languages=("fr", "en"),
                 instruction_languages=None, language_mention=None, foreign_language_mention=None, formats=None,
                 kv_fraction=KV_FRACTION):
        """instruction_languages: {language: weight}, instead of the weights of foreign_fraction,
        favored_languages and kv_fraction (`kv` among them for key-value prompts). language_mention / foreign_language_mention: {none, explicit, source: weight}
        of a prompt in the audio's language / in another one."""
        self.audio_language = audio_language
        self.hesitations = list(hesitations)
        if not self.hesitations:
            raise ValueError(f"no hesitations given for {audio_language!r}: the disfluency prompts need examples")
        self.instruction_languages = instruction_languages or with_kv(
            self.weights(directory, audio_language, foreign_fraction, favored_languages), kv_fraction)
        self.language_mention = language_mention or LANGUAGE_MENTION
        self.foreign_language_mention = foreign_language_mention or FOREIGN_LANGUAGE_MENTION
        self.formats = formats or FORMATS
        if set(self.formats) - set(FORMATS):
            raise ValueError(f"unknown formats {sorted(set(self.formats) - set(FORMATS))}, expected {list(FORMATS)}")
        for mention in (self.language_mention, self.foreign_language_mention):
            if set(mention) - {"none", *AXES["language"]}:
                raise ValueError(f"language mention: {sorted(mention)}, expected none, explicit, source")
        self.files = {}
        for name in set(self.instruction_languages) - {KV}:
            path = os.path.join(directory, f"{name}.json")
            with open(path, encoding="utf-8") as f:
                self.files[name] = json.load(f)
            self.validate(self.files[name], path)

    @staticmethod
    def weights(directory, audio_language, foreign_fraction, favored_languages):
        """{language: weight} of the instruction languages: the files of `directory`."""
        files = sorted(f[:-5] for f in os.listdir(directory) if f.endswith(".json"))
        if audio_language not in files:
            raise ValueError(f"no instruction file {audio_language}.json in {directory}")
        favored = [l for l in favored_languages if l in files and l != audio_language]
        others = [l for l in files if l != audio_language and l not in favored]
        share = foreign_fraction / (len(favored) + bool(others))
        return {audio_language: 1 - foreign_fraction, **{l: share for l in favored},
                **{l: share / len(others) for l in others}}

    def validate(self, lang, where):
        registers = lang.get("registers") or [None]

        def check(entries, at):
            """Every entry in a known register, and some entry for each register: in a list that
            addresses the listener, MIN_PER_REGISTER entries of each register."""
            for entry in entries:
                if isinstance(entry, dict) and set(entry) - set(registers):
                    raise ValueError(f"{where}: {at}: registers {sorted(entry)}, expected {registers}")
            addressed = any(isinstance(entry, dict) for entry in entries)
            for register in registers:
                n = sum(isinstance(entry, dict) and register in entry for entry in entries)
                if not in_register(entries, register) or (addressed and n < MIN_PER_REGISTER):
                    raise ValueError(f"{where}: {at}: {n} entries in the register {register!r}, "
                                     f"expected {MIN_PER_REGISTER}")

        if self.audio_language not in lang["language_names"]:
            raise ValueError(f"{where}: no name for the audio language {self.audio_language!r} in language_names")
        for fmt, kinds in BASE_KINDS.items():
            check([entry for kind in kinds for entry in lang["bases"].get(kind, [])], f"bases of {fmt}")
        for axis, values in AXES.items():
            for value in values:
                part = lang["axes"].get(axis, {}).get(value)
                if part is None or any(not part.get(form) for form in FORMS):
                    raise ValueError(f"{where}: axes.{axis}.{value} needs non-empty {FORMS}")
                for form in ("clause", "sentence"):
                    check(part[form], f"axes.{axis}.{value}.{form}")
                if "{ex}" in json.dumps(part, ensure_ascii=False) and axis != "disfluencies" \
                        and not lang["examples"].get(axis):
                    raise ValueError(f"{where}: axes.{axis} uses {{ex}} but has no examples")
        if "{}" not in lang.get("quotes", ""):
            raise ValueError(f"{where}: quotes must be a template with {{}}, like \"« {{}} »\"")

    def compose(self, rng, nocasepunc=None, events=None, disfluencies=None, fmt=None, instruction_language=None,
                mention=None, numbers=None, language_tags=None):
        """A prompt asking for the given constraints: nocasepunc True (lowercase, no punctuation),
        False (case and punctuation), "lowercase" (lowercase, with punctuation), "nopunct" (case, no
        punctuation; kv only) or None (not mentioned); events / disfluencies True (keep),
        False (drop) or None; numbers "digits", "words" or None; language_tags True (language tags),
        False (no tags) or None. `fmt`, `instruction_language` and `mention`
        (none, explicit, source) force a format, an instruction language (`kv` too) or the language mention."""
        name = instruction_language or weighted(rng, self.instruction_languages)
        wanted = [(axis, value if isinstance(value, str) else "yes" if value else "no")
                  for axis, value in (("nocasepunc", nocasepunc), ("events", events),
                                      ("disfluencies", disfluencies), ("numbers", numbers),
                                      ("language_tags", language_tags)) if value is not None]
        if name != KV and nocasepunc in KV_ONLY_VALUES["nocasepunc"]:
            raise ValueError(f"nocasepunc={nocasepunc} only has key-value lines")
        if name == KV:          # always "Language: auto", whatever the mention
            wanted.append(("language", "source"))
            return kv_prompts.compose(rng, "transcribe", kv_prompts.fields_of(wanted))
        lang = self.files[name]
        mention = mention or weighted(rng, self.language_mention if name == self.audio_language
                                      else self.foreign_language_mention)
        if mention != "none":
            wanted.append(("language", mention))
        rng.shuffle(wanted)
        fmt = fmt or weighted(rng, self.formats)
        # the base, among all the bases of the kinds the format allows; the prompt takes its register
        kind, base = rng.choice([(kind, entry) for kind in BASE_KINDS[fmt] for entry in lang["bases"].get(kind, [])])
        register = next(iter(base)) if isinstance(base, dict) else rng.choice(lang.get("registers") or [None])

        def text(entry, axis=None):
            entry = entry if isinstance(entry, str) else entry[register]
            if "{ex}" in entry:
                pool = [lang["quotes"].format(h) for h in self.hesitations] if axis == "disfluencies" \
                    else lang["examples"][axis]
                entry = entry.replace("{ex}", join_in(lang, rng.sample(pool, rng.randint(1, min(3, len(pool)))),
                                                      "or"))
            return entry.replace("{lang}", lang["language_names"][self.audio_language])

        def parts(form):
            return [text(rng.choice(in_register(lang["axes"][axis][value][form], register)), axis)
                    for axis, value in wanted]

        base = text(base)
        end = lang["question_mark"] if kind == "question" else "."
        if not wanted:
            return base + end
        if fmt == "fused":
            # a comma after a long base, or one with its own clause ("Écris ce que tu entends, en
            # minuscules"): without it, the constraint reads as part of the base ("sans rien omettre en minuscules")
            long_base = len(base.split()) > 5 or lang.get("comma", ",") in base
            comma = lang.get("comma", ",") + " " if long_base or rng.random() < 0.3 else " "
            return f"{base}{comma}{join_in(lang, parts('clause'), 'and')}{end}"
        if fmt == "sentences":
            return " ".join([base + end] + parts("sentence"))
        if fmt == "lines":
            return "\n".join([base + end] + parts("sentence"))
        head = base + (lang["colon"] if rng.random() < 0.5 else end)
        bullet, cap = rng.choice(lang["bullets"]), rng.random() < 0.5
        return "\n".join([head] + [bullet.format(n=i + 1) + (capitalize(p) if cap else p)
                                   for i, p in enumerate(parts("clause"))])


class PromptParser:
    """Parses a prompt of PromptComposer back (the inverse of compose): (instruction language, {axis: value});
    a key-value prompt gives (`kv`, ...), its `Language: auto` the language `source`."""

    def __init__(self, audio, hesitations):
        self.audio = audio
        self.files = {l: json.load(open(os.path.join(DEFAULT_DIR, f"{l}.json"), encoding="utf-8")) for l in PROMPT_LANGS}
        self.grammars = {l: self._grammar(l, hesitations) for l in PROMPT_LANGS}

    @staticmethod
    def _variants(entry):
        return list(entry.values()) if isinstance(entry, dict) else [entry]

    def _grammar(self, name, hesitations):
        lang = self.files[name]
        conj = "|".join(re.escape(lang[w]) for w in ("and", "or"))
        comma = re.escape(lang.get("comma", ","))

        def item_list(items):
            item = "(?:" + "|".join(re.escape(i) for i in sorted(items, key=len, reverse=True)) + ")"
            return f"{item}(?:(?:{comma}|,)?\\s*(?:(?:{conj})\\s*)?{item})*"

        names = "(?:" + "|".join(re.escape(n) for n in sorted(lang["language_names"].values(), key=len,
                                                                 reverse=True)) + ")"

        def pattern(text, axis=None):
            parts = re.split(r"(\{ex\}|\{lang\})", text)
            out = []
            for p in parts:
                if p == "{lang}":
                    out.append(names)
                elif p == "{ex}":
                    pool = [lang["quotes"].format(h) for h in hesitations] if axis == "disfluencies" \
                        else lang["examples"].get(axis, [])
                    out.append(item_list(pool))
                else:
                    out.append(re.escape(p))
            return re.compile("".join(out), re.IGNORECASE)

        bases = [pattern(v) for kind in lang["bases"].values() for e in kind for v in self._variants(e)]
        phrases = []
        for axis, values in lang["axes"].items():
            if axis not in AXES:
                continue
            for value, forms in values.items():
                for form in FORMS:
                    phrases += [(pattern(v, axis), axis, value) for e in forms[form] for v in self._variants(e)]
        sep = re.compile(rf"\s+|[{re.escape(PARSE_PUNCT)}{comma}]|(?:{conj})(?=\s|\S)|^[-*] |(?<=\n)[-*] |\d+\. ",
                         re.MULTILINE)
        return bases, phrases, sep

    def parse(self, prompt):
        """(language, {axis: value}) or None. The audio language is tried first."""
        if is_kv(prompt):
            kv = kv_prompts.parse(prompt)
            if kv is None or kv[0] != "transcribe" or kv[2] is not None:
                return None
            found = kv_prompts.constraints(kv[1], KV_AXES)
            return None if found is None or found[1] else (KV, found[0])
        for name in [self.audio] + [l for l in PROMPT_LANGS if l != self.audio]:
            found = self._parse(name, prompt)
            if found is not None:
                return name, found
        return None

    def _parse(self, name, prompt):
        bases, phrases, sep = self.grammars[name]
        text = prompt.strip()
        starts = sorted({m.end() for b in bases if (m := b.match(text))}, reverse=True)
        for start in starts:
            found = self._rest(text, start, phrases, sep, {}, set())
            if found is not None:
                return found
        return None

    def _rest(self, text, pos, phrases, sep, found, dead):
        """Depth-first: separators and constraint phrases up to the end, each axis one value."""
        if pos == len(text):
            return dict(found)
        if pos in dead:
            return None
        ends = []
        for pat, axis, value in phrases:
            m = pat.match(text, pos)
            if m and m.end() > pos and found.get(axis, value) == value:
                ends.append((m.end(), axis, value))
        for end, axis, value in sorted(ends, reverse=True):
            had = axis in found
            found[axis] = value
            r = self._rest(text, end, phrases, sep, found, dead)
            if not had:
                del found[axis]
            if r is not None:
                return r
        m = sep.match(text, pos)
        if m and m.end() > pos:
            r = self._rest(text, m.end(), phrases, sep, found, dead)
            if r is not None:
                return r
        dead.add(pos)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=DEFAULT_DIR, help="directory of the instruction files (default: %(default)s)")
    p.add_argument("--audio-language", default="fr", help="language of the audio (default: %(default)s)")
    p.add_argument("--hesitations", nargs="+", default=["euh", "hmm"],
                   help="hesitations of the audio language, the examples of the disfluencies (default: %(default)s)")
    p.add_argument("--instruction-language", default=None,
                   help="language of the instructions, kv for key-value prompts (default: the audio's)")
    p.add_argument("--mention", choices=["none", "explicit", "source"], help="force the language mention")
    p.add_argument("--nocasepunc", choices=["yes", "no", "lowercase"],
                   help="ask for lowercase without punctuation (yes), with case and punctuation (no) "
                        "or lowercase with punctuation (lowercase)")
    p.add_argument("--events", choices=["yes", "no"], help="ask to keep (yes) or drop (no) the [tags]")
    p.add_argument("--disfluencies", choices=["yes", "no"], help="ask to keep (yes) or drop (no) the hesitations")
    p.add_argument("--numbers", choices=AXES["numbers"], help="ask for numbers in digits or in words")
    p.add_argument("--language-tags", choices=["yes", "no"],
                   help="ask for the language tags (<fr>) before the text (yes) or for none (no)")
    p.add_argument("--all", action="store_true", help="every combination of the constraints")
    p.add_argument("--format", choices=list(FORMATS), help="only this format")
    p.add_argument("-n", type=int, default=5, help="prompts per combination")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    instruction = args.instruction_language or args.audio_language
    composer = PromptComposer(args.dir, args.audio_language, args.hesitations, instruction_languages={instruction: 1.0})
    rng = random.Random(args.seed)
    yes_no = {"yes": True, "no": False, None: None}
    if args.all:
        combos = itertools.product((None, True, False, "lowercase"), (None, True, False), (None, True, False))
    else:
        combos = [(yes_no.get(args.nocasepunc, args.nocasepunc), yes_no[args.events], yes_no[args.disfluencies])]
    for nocasepunc, events, disfluencies in combos:
        print(f"### nocasepunc={nocasepunc} events={events} disfluencies={disfluencies}")
        for _ in range(args.n):
            print(composer.compose(rng, nocasepunc, events, disfluencies, args.format, mention=args.mention,
                                   numbers=args.numbers, language_tags=yes_no[args.language_tags]))
            print("--")


if __name__ == "__main__":
    main()
