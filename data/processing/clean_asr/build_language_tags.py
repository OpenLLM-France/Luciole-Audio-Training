"""Versions of the train lines of the clean/ base outputs whose prompt asks for the language tags or
for none (compose_asr_prompts.py / compose_ast_prompts.py `language_tags` axis).

    nemo/asr/<lang>/clean/<Dataset>/train.jsonl  -> nemo/asr/<lang>/clean/<Dataset>/language_tags/train.jsonl
    nemo/ast/<pair>/clean/<Dataset>/train.jsonl  -> nemo/ast/<pair>/clean/<Dataset>/language_tags/train.jsonl

`--yes` of the lines (default 2/3) ask for the tags: the answer starts with the tag of the language
of the audio ("<fr> Bonjour."; the source language when translating, as in CVCodeSwitchingAST); the
others ask for no tag, the answer is the base one. custom_metadata.language_tags: true / false.
Only monolingual read corpora (DATASETS): a language change inside a line would need a tag of its own.

ASR: the base prompt is parsed back (compose_asr_prompts.PromptParser) and composed anew in the same
instruction language, with the same constraints and language mention, plus language_tags; a prompt
that does not parse leaves its line out (`unparsed`). AST: a new prompt for the pair, with
language_tags. Lines with an empty answer are left out. At most --max-lines lines per file, drawn
at random; the draws are seeded by the audio path and offset.

The base files are read, never written.

    python data/processing/clean_asr/build_language_tags.py --dry-run --max-lines 1000
    python data/processing/clean_asr/build_language_tags.py --jobs 16
"""
import argparse
import glob
import json
import multiprocessing
import os
import random
import sys
from collections import Counter
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
CONTEXTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "contexts")
sys.path.insert(0, CONTEXTS)
sys.path.insert(0, HERE)
from compose_asr_prompts import DEFAULT_DIR, PromptComposer, PromptParser  # noqa: E402
from kv_prompts import KEYWORDS as KV_KEYWORDS  # noqa: E402
from compose_ast_prompts import AstPromptComposer  # noqa: E402

DATASETS = {"asr": ["CommonVoice", "FLEURS", "Multilingual_LibriSpeech", "VoxPopuli", "Speech-MASSIVE"],
            "ast": ["CoVoST", "CommonVoice*2*"]}
OUTPUT = "language_tags"


def hesitations(lang):
    from clean_asr import Disfluencies
    try:
        return [form for form, _ in Disfluencies.forms(lang)]
    except ValueError:
        return ["euh"]


@lru_cache(maxsize=None)
def asr_tools(lang):
    parser = PromptParser(lang, hesitations(lang))
    return lru_cache(maxsize=200_000)(parser.parse), PromptComposer(DEFAULT_DIR, lang, hesitations(lang))


@lru_cache(maxsize=None)
def ast_composer(source, target):
    return AstPromptComposer(DEFAULT_DIR, source, target)


def base_files(nemo):
    for task, names in DATASETS.items():
        for name in names:
            for path in sorted(glob.glob(os.path.join(nemo, task, "*", "clean", name, "train.jsonl"))):
                yield task, path


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def new_line(d, task, pair, rng, yes, stats):
    """The line with its new prompt and answer, or None to leave it out."""
    turns = d["conversations"]
    first_audio = next((i for i, t in enumerate(turns) if t.get("type") == "audio"), None)
    prompts = [t for t in turns[:first_audio or 0] if t.get("from") == "User" and t.get("type") == "text"]
    answers = [t for t in turns if t.get("from") == "Assistant" and t.get("type") == "text"]
    if first_audio is None or len(prompts) != 1 or len(answers) != 1:
        stats["other_layout"] += 1
        return None
    prompt, answer = prompts[0], answers[0]
    if not answer["value"].strip():
        stats["empty_answer"] += 1
        return None
    if answer["value"].lstrip().startswith("<"):
        stats["answer_starts_with_tag"] += 1
        return None
    if prompt["value"].partition("\n\n")[1] or f"\n{KV_KEYWORDS}" in prompt["value"]:
        stats["hotwords"] += 1
        return None
    if task == "asr":
        lang = pair
        parse, composer = asr_tools(lang)
        parsed = parse(prompt["value"])
        if parsed is None:
            stats["unparsed"] += 1
            return None
        name, constraints = parsed
        kw = {axis: {"yes": True, "no": False}.get(v, v) for axis, v in constraints.items()
              if axis not in ("language", "language_tags")}
        text = composer.compose(rng, instruction_language=name, mention=constraints.get("language", "none"),
                                language_tags=yes, **kw)
    else:
        lang, target = pair.split("-")
        text = ast_composer(lang, target).compose(rng, language_tags=yes)
    prompt["value"] = text
    if yes:
        answer["value"] = f"<{lang}> {answer['value']}"
    d["custom_metadata"] = {**d.get("custom_metadata", {}), "language_tags": yes}
    stats["yes" if yes else "no"] += 1
    return d


def process(job):
    task, path, args = job
    pair = path.split(os.sep)[-4]          # <lang> or <src>-<tgt>
    total = count_lines(path)
    keep = min(1.0, args.max_lines / total) if args.max_lines else 1.0
    out_path = os.path.join(os.path.dirname(path), OUTPUT, "train.jsonl")
    stats, example = Counter(), None
    out = None
    if not args.dry_run:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        out = open(out_path + ".tmp", "w", encoding="utf-8")
    with open(path, encoding="utf-8") as f:
        for line in f:
            stats["lines"] += 1
            d = json.loads(line)
            audio = next((t for t in d["conversations"] if t.get("type") == "audio"), {})
            rng = random.Random(f"{args.seed}|{OUTPUT}|{audio.get('value')}|{audio.get('offset', d.get('offset', ''))}")
            if rng.random() >= keep:
                continue
            d = new_line(d, task, pair, rng, rng.random() < args.yes, stats)
            if d is None:
                continue
            if example is None and d["custom_metadata"]["language_tags"]:
                example = [t["value"][:100] for t in d["conversations"] if t.get("type") == "text"]
            if out:
                out.write(json.dumps(d, ensure_ascii=False) + "\n")
    if out:
        out.close()
        os.chmod(out_path + ".tmp", os.stat(path).st_mode & 0o7777)
        os.replace(out_path + ".tmp", out_path)
    return out_path, stats, example


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nemo", default=os.path.join(os.environ.get("DATA_FOLDER", ""), "nemo"),
                   help="the nemo/ directory (default: $DATA_FOLDER/nemo)")
    p.add_argument("--yes", type=float, default=2 / 3, help="share of the lines asking for the tags")
    p.add_argument("--max-lines", type=int, default=100_000, help="lines per file at most (0: all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    args = p.parse_args()
    if not os.environ.get("DATA_FOLDER") and args.nemo == "nemo":
        p.error("set $DATA_FOLDER or --nemo")
    jobs = [(task, path, args) for task, path in base_files(args.nemo)]
    total = Counter()
    with multiprocessing.Pool(args.jobs) as pool:
        for out_path, stats, example in pool.imap_unordered(process, jobs):
            total.update(stats)
            print(f"{out_path}: {dict(stats)}", flush=True)
            if example:
                print(f"    {example}", flush=True)
    print(f"TOTAL {len(jobs)} files: {dict(total)}", flush=True)


if __name__ == "__main__":
    main()
