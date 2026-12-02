"""formatted/CVMultiTurn: multi-turn conversations of key-value prompts over CommonVoice clips, built
from the formatted/ CommonVoice ASR and AST lines (their full/ texts, rendered by kv_render.py).

    nemo/asr/<lang>/formatted/CommonVoice/full/train_{digits,words}.jsonl            the transcripts
    nemo/ast/<src>-<tgt>/formatted/CommonVoice<SRC>2<TGT>/full/train_{digits,words}.jsonl  the translations
    nemo/misc/multilang/formatted/VoxLingua_lang_identification/full/train.jsonl     shared_prompt LID clips
        -> nemo/misc/multilang/formatted/CVMultiTurn/
             per_turn/train.jsonl       a kv prompt at each turn (transcribe, translate, identify language)
                                        about the current clip; a turn that moves to a new clip carries it
             shared_prompt/train.jsonl  one kv prompt, then several clips each answered by it

Tasks: transcribe, translate, identify language only. A clip joins its transcript and translations on
the clip stem (common_voice_fr_19344297): a French clip has the transcript and 7 translations, the
others the transcript and the French translation.

per_turn: 1-3 clips (CLIPS), 2-5 content turns (TURNS), at least one per clip; the first clip in
French, English or another language (FIRST_LANG), a new clip in another language half of the time;
each turn a task the clip has not answered yet (identify language LID_SHARE of them), its combination
drawn by kv_render.draw.

shared_prompt: 2-5 clips (CLIPS_SHARED), a task by SHARED_TASKS; the combination drawn for the first
clip, the next clips among those it is feasible for (the same text language, case, number format);
with Source language in the prompt, all the clips in it; Language: auto lets the clips of a
transcription be in different languages. identify language clips come from VoxLingua (106 languages).

    python data/processing/clean_asr/build_formatted_multiturn.py [--n 1000000] [--overwrite]
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

import clean_asr as C

sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "contexts"))
sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "datasets2nemo", "multilang"))
import kv_prompts  # noqa: E402
import kv_render  # noqa: E402
from voxlingua107_languages import LANGUAGES  # noqa: E402

ROOT = os.path.join(os.environ["DATA_FOLDER"], "nemo")
OUT = os.path.join(ROOT, "misc", "multilang", "formatted", "CVMultiTurn")
NAMES = {code: name for code, name, _ in LANGUAGES.values()}
LANGS = ["fr", "en", "de", "es", "it", "nl", "pt", "ar"]
FIRST_LANG = {"fr": 0.55, "en": 0.35, "other": 0.10}
CLIPS = {1: 0.85, 2: 0.11, 3: 0.04}
TURNS = {2: 0.35, 3: 0.30, 4: 0.25, 5: 0.10}
CLIPS_SHARED = {2: 0.35, 3: 0.30, 4: 0.25, 5: 0.10}
NEW_CLIP_OTHER_LANG = 0.5
LID_SHARE = 0.10
SHARED_TASKS = {"transcribe": 0.45, "translate": 0.45, "identify language": 0.10}
STEM_RE = re.compile(r"(common_voice_[a-z]+_\d+)")


def choice(rng, weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def load_items(path_digits, clips, task, lang):
    """Adds the lines of full/<split>_{digits,words}.jsonl to clips[stem]["items"][task]:
    {format: (text, custom)}."""
    for fmt in ("digits", "words"):
        path = path_digits.replace("_digits.jsonl", f"_{fmt}.jsonl")
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            audio = next(t for t in d["conversations"] if t.get("type") == "audio")
            stem = STEM_RE.search(audio["value"])[1]
            clip = clips.setdefault(stem, {"audio": audio, "lang": lang, "items": defaultdict(dict)})
            clip["items"][task][fmt] = (d["conversations"][-1]["value"], d["custom"])


def load_clips():
    clips = {}
    for lang in LANGS:
        load_items(f"{ROOT}/asr/{lang}/formatted/CommonVoice/full/train_digits.jsonl", clips, "transcribe", lang)
    for path in sorted(glob.glob(f"{ROOT}/ast/*-*/formatted/CommonVoice*/full/train_digits.jsonl")):
        src, tgt = path.split("/ast/")[1].split("/")[0].split("-")
        load_items(path, clips, f"translate:{tgt}", src)
    by_lang = defaultdict(list)
    for stem, clip in clips.items():
        if "transcribe" in clip["items"]:          # the clips missing from clean/ ASR are left out
            by_lang[clip["lang"]].append(stem)
    for v in by_lang.values():
        v.sort()
    print({k: len(v) for k, v in by_lang.items()})
    return clips, by_lang


def lid_clips():
    out = []
    path = os.path.join(ROOT, "misc", "multilang", "formatted", "VoxLingua_lang_identification", "full", "train.jsonl")
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        out.append((d["conversations"][0], d["custom"]["label"]))
    return out


def lid_turn(rng, lang, name):
    prompt = kv_prompts.compose(rng, "identify language", [("Language name", "yes" if name else "no")])
    return prompt, NAMES[lang] if name else f"<{lang}>"


def formats_of(item):
    return tuple(f for f in ("digits", "words") if f in item)


def render(rng, item, combo=None):
    """(prompt, text, combo) of an item ({format: (text, custom)}) with a drawn combination, or with
    `combo` when it is feasible for the item; None when not."""
    formats = formats_of(item)
    text, custom = item[formats[0]]
    if combo is None:
        drawn = kv_render.draw(rng, custom, text, 1, formats)
        if not drawn:
            return None
        combo = drawn[0]
    elif combo["numbers"] not in formats or \
            combo not in [c for c, w in kv_render.pool(custom, text, formats) if w > 0]:
        return None
    text, custom = item[combo["numbers"]]
    out = kv_render.render(text, custom, combo)
    if not out or kv_render.check(out, combo, combo["numbers"]):
        return None
    return kv_render.prompt(rng, combo, combo["numbers"], custom), out, combo


def draw_clip(rng, by_lang, lang=None, avoid=None):
    if lang is None:
        first = choice(rng, FIRST_LANG)
        lang = first if first != "other" else rng.choice([x for x in LANGS if x not in ("fr", "en")])
    elif avoid is not None and rng.random() < NEW_CLIP_OTHER_LANG:
        lang = rng.choice([x for x in LANGS if x != avoid])
    return rng.choice(by_lang[lang])


def per_turn(rng, clips, by_lang):
    n_clips = choice(rng, CLIPS)
    n_turns = max(choice(rng, TURNS), n_clips)
    per_clip = [1] * n_clips
    for _ in range(n_turns - n_clips):
        per_clip[rng.randrange(n_clips)] += 1
    conv, tasks, used, last_lang = [], [], set(), None
    for k in per_clip:
        stem = draw_clip(rng, by_lang, None if last_lang is None else last_lang, avoid=last_lang)
        while stem in used:
            stem = draw_clip(rng, by_lang, None if last_lang is None else last_lang, avoid=last_lang)
        used.add(stem)
        clip = clips[stem]
        last_lang = clip["lang"]
        left = sorted(clip["items"]) + ["identify language"]
        first = True
        for _ in range(k):
            if not left:
                break
            task = "identify language" if "identify language" in left and rng.random() < LID_SHARE else \
                rng.choice([t for t in left if t != "identify language"] or left)
            left.remove(task)
            if task == "identify language":
                prompt, text = lid_turn(rng, clip["lang"], rng.random() < kv_render.WEIGHTS["language_name"])
            else:
                r = render(rng, clip["items"][task])
                if r is None:
                    continue
                prompt, text, _ = r
            conv.append({"from": "User", "value": prompt, "type": "text"})
            if first:
                conv.append(dict(clip["audio"]))
                first = False
            conv.append({"from": "Assistant", "value": text, "type": "text"})
            tasks.append(task.split(":")[0])
    return conv, tasks


def shared_prompt(rng, clips, by_lang, lid):
    task = choice(rng, SHARED_TASKS)
    n = choice(rng, CLIPS_SHARED)
    conv = []
    if task == "identify language":
        prompt, _ = lid_turn(rng, "fr", name := rng.random() < kv_render.WEIGHTS["language_name"])
        conv.append({"from": "User", "value": prompt, "type": "text"})
        for audio, lang in rng.sample(lid, n):
            conv += [dict(audio), {"from": "Assistant", "value": NAMES[lang] if name else f"<{lang}>", "type": "text"}]
        return conv, task
    if task == "translate":
        target = rng.choice(LANGS)
        key = f"translate:{target}"
        sources = [x for x in LANGS if x != target] if target == "fr" else ["fr"]
    else:
        key, sources = "transcribe", None
    combo, source_named, tries = None, False, 0
    while len(conv) < 1 + 2 * n and tries < 20 * n:
        tries += 1
        if sources is None:
            stem = draw_clip(rng, by_lang)
        else:
            lang = conv_lang if source_named else rng.choice(sources)
            stem = rng.choice(by_lang[lang])
        clip = clips[stem]
        if key not in clip["items"] or any(t.get("value") == clip["audio"]["value"] for t in conv):
            continue
        r = render(rng, clip["items"][key], combo)
        if r is None:
            continue
        prompt, text, c = r
        if combo is None:
            combo, conv_lang = c, clip["lang"]
            source_named = "Source language:" in prompt
            conv.append({"from": "User", "value": prompt, "type": "text"})
        conv += [dict(clip["audio"]), {"from": "Assistant", "value": text, "type": "text"}]
    return conv, key.split(":")[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=1000000, help="conversations per version")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=OUT)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    OUT_DIR = args.out
    todo = [v for v in ("per_turn", "shared_prompt")
            if args.overwrite or not os.path.exists(os.path.join(OUT_DIR, v, "train.jsonl"))]
    if not todo:
        print(f"{OUT_DIR}: exists (use --overwrite)")
        return
    clips, by_lang = load_clips()
    lid = lid_clips()
    for version in todo:
        os.makedirs(os.path.join(OUT_DIR, version), exist_ok=True)
        stats = Counter()
        path = os.path.join(OUT_DIR, version, "train.jsonl")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            for i in range(args.n):
                rng = random.Random(f"{args.seed}|{version}|{i}")
                if version == "per_turn":
                    conv, tasks = per_turn(rng, clips, by_lang)
                else:
                    conv, task = shared_prompt(rng, clips, by_lang, lid)
                    tasks = [task]
                answers = sum(t["from"] == "Assistant" for t in conv)
                if not answers:
                    stats["empty"] += 1
                    continue
                stats[f"answers {answers}"] += 1
                stats[f"audios {sum(t.get('type') == 'audio' for t in conv)}"] += 1
                for t in tasks:
                    stats[f"task {t}"] += 1
                rec = {"id": f"cvmultiturn_{version}_{i}", "conversations": conv,
                       "custom": {"dataset_name": f"CVMultiTurn_{version}", "language": "mul", "tasks": tasks}}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
        print(f"{version}: {dict(sorted(stats.items()))}")


if __name__ == "__main__":
    main()
