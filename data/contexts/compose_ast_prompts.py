"""Compose translation (AST) prompts from the `ast` section of data/contexts/compositional/<lang>.json.

A prompt names the languages as its `mention` says, drawn per prompt (`MENTION`):
  target         Traduis cet audio en anglais
  source_target  Traduis cet audio de l'allemand en anglais
  implicit       Traduis cet audio (no language: the target is the language of the instruction,
                 so these prompts are always written in the target language)

The instruction language is drawn per prompt among the source and target languages, with a small
share for French and English, then for the other files (`instruction_weights`), and the key-value
prompts for `kv_fraction` of them (rules in kv.json, kv_prompts.py): `Task: translate` first, then in
random order `Language: <target>`, `Source language: <source>` (source_target mention; never
implicit) and the lines of the events, numbers and language tags:
  Task: translate
  Source language: <de>
  Language: <en>
  Digits: yes

The `ast` section of an instruction file has:
  bases         {mention: {kind: [entries]}}, kinds: imperative, question, noun; an entry is a string
                (any register) or {register: text}, as in compose_asr_prompts.py
  source_names  optional, {language: text}: what {src} is replaced with when the name needs a
                preposition or an article ("de l'arabe", "du français"); default: language_names
Placeholders: {tgt} and {src_name} are the bare language_names, {src} is as above.

`events`: the prompt also asks for the [tags] of non-speech events, with the `axes.events.yes`
entries of the ASR prompts (compose_asr_prompts.py), in the register of the base: a clause after
the request or a sentence after it (`EVENTS_FORMATS`).
`numbers` (digits, words): the prompt also asks for that format of the numbers, with the
`axes.numbers` entries, in the same way (after the events when both are asked for).
`language_tags` (yes, no): the prompt also asks for the language tags of the audio (<fr>, at each
language change) or for none, with the `axes.language_tags` entries, in the same way (last).

Usage:
    python data/contexts/compose_ast_prompts.py --source de --target en --instruction-language fr -n 10
    python data/contexts/compose_ast_prompts.py --source de --target en --instruction-language en --mention implicit
    python data/contexts/compose_ast_prompts.py --source fr --target en --events -n 10
"""
import argparse
import json
import os
import random

import kv_prompts
from compose_asr_prompts import DEFAULT_DIR, MIN_PER_REGISTER, capitalize, in_register, join_in, weighted
from kv_prompts import FRACTION as KV_FRACTION, KV, with_kv


MENTION = {"target": 0.55, "source_target": 0.30, "implicit": 0.15}
KINDS = ("imperative", "question", "noun")
SOURCE_OR_TARGET, FAVORED, OTHERS = 0.47, 0.04, 0.02   # the shares of the instruction languages
FAVORED_LANGUAGES = ("fr", "en")
# what the entries of each mention must and must not name
REQUIRED = {"target": ["{tgt}"], "source_target": ["{tgt}"], "implicit": []}
FORBIDDEN = {"target": ["{src}", "{src_name}"], "source_target": [], "implicit": ["{tgt}", "{src}", "{src_name}"]}
EVENTS_FORMATS = {"fused": 0.5, "sentences": 0.5}   # how an events / numbers prompt states them


def instruction_weights(directory, source, target):
    """{language: weight}: source and target SOURCE_OR_TARGET each, FAVORED shared by French and English
    and OTHERS by the other files. A pair of French and English has no favored language left."""
    files = sorted(f[:-5] for f in os.listdir(directory) if f.endswith(".json"))
    favored = [l for l in FAVORED_LANGUAGES if l not in (source, target)]
    others = [l for l in files if l not in (source, target, *FAVORED_LANGUAGES)]
    return {source: SOURCE_OR_TARGET, target: SOURCE_OR_TARGET, **{l: FAVORED / len(favored) for l in favored},
            **{l: OTHERS / len(others) for l in others}}


class AstPromptComposer:
    """Prompts for the pair `source` -> `target`; `compose` gives one prompt."""

    def __init__(self, directory, source, target, instruction_languages=None, mention=None, kv_fraction=KV_FRACTION):
        """instruction_languages: {language: weight} (`kv` among them for key-value prompts), instead of
        instruction_weights and kv_fraction."""
        self.source, self.target = source, target
        self.instruction_languages = instruction_languages or with_kv(instruction_weights(directory, source, target),
                                                                      kv_fraction)
        self.mention = mention or MENTION
        if set(self.mention) - set(MENTION):
            raise ValueError(f"mention: {sorted(self.mention)}, expected {list(MENTION)}")
        names = set(self.instruction_languages) - {KV} | ({target} if self.mention.get("implicit") else set())
        self.files = {}
        for name in names:
            path = os.path.join(directory, f"{name}.json")
            with open(path, encoding="utf-8") as f:
                self.files[name] = json.load(f)
            self.validate(self.files[name], path)

    def validate(self, lang, where):
        section = lang.get("ast")
        if section is None:
            raise ValueError(f"{where}: no `ast` section")
        for language in (self.source, self.target):
            if language not in lang["language_names"]:
                raise ValueError(f"{where}: no name for {language!r} in language_names")
        registers = lang.get("registers") or [None]
        for mention in MENTION:
            entries = [e for kind in KINDS for e in section["bases"][mention].get(kind, [])]
            for entry in entries:
                if isinstance(entry, dict) and set(entry) - set(registers):
                    raise ValueError(f"{where}: ast.{mention}: registers {sorted(entry)}, expected {registers}")
                for text in ([entry] if isinstance(entry, str) else entry.values()):
                    if any(p not in text for p in REQUIRED[mention]) or any(p in text for p in FORBIDDEN[mention]):
                        raise ValueError(f"{where}: ast.{mention}: wrong placeholders in {text!r}")
                    if mention == "source_target" and "{src}" not in text and "{src_name}" not in text:
                        raise ValueError(f"{where}: ast.{mention}: no source language in {text!r}")
            for register in registers:
                n = sum(isinstance(e, dict) and register in e for e in entries)
                if not in_register(entries, register) or (any(isinstance(e, dict) for e in entries)
                                                          and n < MIN_PER_REGISTER):
                    raise ValueError(f"{where}: ast.{mention}: {n} entries in the register {register!r}, "
                                     f"expected {MIN_PER_REGISTER}")

    def compose(self, rng, instruction_language=None, mention=None, events=False, numbers=None, language_tags=None):
        """One prompt; `instruction_language` and `mention` force them; `events` asks for the [tags],
        `numbers` (digits, words) for that format of the numbers, `language_tags` True / False for the
        language tags of the audio / for none."""
        name = instruction_language
        if name is None and mention != "implicit":
            name = weighted(rng, self.instruction_languages)
        wanted = ([("events", "yes")] if events else []) + ([("numbers", numbers)] if numbers else []) \
            + ([("language_tags", "yes" if language_tags else "no")] if language_tags is not None else [])
        if name == KV:
            named = {m: w for m, w in self.mention.items() if m != "implicit"}
            mention = mention or (weighted(rng, named) if named else "target")
            if mention == "implicit":
                raise ValueError("a key-value prompt always names the target")
            fields = [("Language", f"<{self.target}>")] \
                + ([("Source language", f"<{self.source}>")] if mention == "source_target" else [])
            return kv_prompts.compose(rng, "translate", fields + kv_prompts.fields_of(wanted))
        mention = mention or weighted(rng, self.mention)
        if mention == "implicit":          # the language of the instruction is what says the target
            if instruction_language not in (None, self.target):
                raise ValueError(f"an implicit prompt is written in the target language, not {instruction_language}")
            name = self.target
        lang = self.files[name]
        bases = lang["ast"]["bases"][mention]
        kind, base = rng.choice([(kind, entry) for kind in KINDS for entry in bases.get(kind, [])])
        register = next(iter(base)) if isinstance(base, dict) else None
        text = base if isinstance(base, str) else base[register]
        names = lang["language_names"]
        source = lang["ast"].get("source_names", names)[self.source]
        text = text.replace("{tgt}", names[self.target]).replace("{src_name}", names[self.source]) \
            .replace("{src}", source)
        end = lang["question_mark"] if kind == "question" else "."
        if not wanted:
            return capitalize(text) + end
        # drawn after the base, so that the prompts without events stay those of before
        register = register or rng.choice(lang.get("registers") or [None])

        def part(axis, value, form):
            entry = rng.choice(in_register(lang["axes"][axis][value][form], register))
            entry = entry if isinstance(entry, str) else entry[register]
            if "{ex}" in entry:
                pool = lang["examples"][axis]
                entry = entry.replace("{ex}", join_in(lang, rng.sample(pool, rng.randint(1, min(3, len(pool)))), "or"))
            return entry

        if weighted(rng, EVENTS_FORMATS) == "fused":
            clauses = join_in(lang, [part(axis, value, "clause") for axis, value in wanted], "and")
            return f"{capitalize(text)}{lang.get('comma', ',')} {clauses}{end}"
        return " ".join([f"{capitalize(text)}{end}"] + [part(axis, value, "sentence") for axis, value in wanted])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=DEFAULT_DIR, help="directory of the instruction files (default: %(default)s)")
    p.add_argument("--source", default="de", help="language of the audio (default: %(default)s)")
    p.add_argument("--target", default="en", help="language of the translation (default: %(default)s)")
    p.add_argument("--instruction-language", help="language of the instructions, kv for key-value prompts (default: drawn)")
    p.add_argument("--mention", choices=list(MENTION), help="force the language mention")
    p.add_argument("--events", action="store_true", help="also ask for the [tags] of non-speech events")
    p.add_argument("--numbers", choices=["digits", "words"], help="also ask for that format of the numbers")
    p.add_argument("--language-tags", choices=["yes", "no"], help="also ask for the language tags / for none")
    p.add_argument("-n", type=int, default=10, help="prompts (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    instruction = {args.instruction_language: 1.0} if args.instruction_language else None
    mention = {args.mention: 1.0} if args.mention else None
    composer = AstPromptComposer(args.dir, args.source, args.target, instruction_languages=instruction, mention=mention)
    rng = random.Random(args.seed)
    for _ in range(args.n):
        print(composer.compose(rng, args.instruction_language, args.mention, args.events, args.numbers,
                               {"yes": True, "no": False}.get(args.language_tags)))


if __name__ == "__main__":
    main()
