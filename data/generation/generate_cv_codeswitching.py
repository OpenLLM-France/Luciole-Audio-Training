"""Build CVCodeSwitching: fake code-switched audio made of 2-5 CommonVoice clips in different languages.

Each example chains 2 to 5 clips of the clean CommonVoice manifests of the 8 Luciole languages
(fr, en, de, es, it, pt, nl, ar), with at least two languages; each clip is used at most once.

    plan   no audio I/O: draws the examples and writes a JSONL plan (one example per line, its clips)
    apply  reads the plan, writes one flac per example and the NeMo manifest

How an example is drawn (plan):
  - number of clips: N_SEGMENTS (2: 35 %, 3: 30 %, 4: 20 %, 5: 15 %); total raw duration <= --max-duration;
  - each next clip is in a language not yet in the example (NEW_LANGUAGE) or in one already there
    (any of them, the previous one included); at least two languages;
  - a language already there is said, PRESENT_SPEAKER_REPEAT of the time, by a speaker of the example
    who already said it (A:fr B:en A:fr), else by a new speaker;
  - a new language is said, PRESENT_SPEAKER_SWITCH of the time, by a speaker already in the example
    (a same-speaker language switch), else by a new speaker;
  - the example is drawn as a pattern of language / speaker slots first, then filled: a speaker slot
    with several languages gets a multilingual speaker (CommonVoice gives a contributor the same
    client_id in every language: ~1,800 such speakers in the clean train), the others one-language
    speakers, whose languages are drawn by their number of clips left;
  - --after-multi stop (default): the plan stops when the multilingual speakers are used up (keeps the
    same-speaker switch share); continue: it goes on with no same-speaker switch (--max-examples).

How the audio is made (apply): each clip is cut to its speech found by Silero VAD (MARGIN_START /
MARGIN_END kept): the leading / trailing silence goes, and so do the clicks of the recorder when
the contributor starts / stops it (an energy threshold would keep them: short but loud). It is
scaled to TARGET_RMS_DB (speech frames, peak capped to -1 dBFS) and gets 20 ms fades; the clips are
separated by 0.15-0.8 s pauses of very low noise. --background of the examples (default 50 %) then
get one noise clip under the whole audio, pauses included (it ties the clips together, whose own
background noise differs), at --min-snr to --max-snr dB (5-50, as build_nonspeech.py) under the
speech: the noise pools and clip draw of data/processing/clean_asr/build_nonspeech.py (Clotho
without voices + distant_noises, checked with Silero VAD). The text does not change (no [noise]:
a background under the speech, as the base files of clean_asr).

Text: the clean transcripts joined by a space. Prompt: an ASR prompt of
data/contexts/compose_asr_prompts.py for one of the languages of the example, with no constraint
(the text is cased and punctuated), that never names one language (no mention, or "the source
language"). --language-tags of the examples (default 50 %) get a prompt that asks for the language
tags (compose_asr_prompts.py language_tags axis) and a tag before the text at each language change:
"<fr> A B <en> C <fr> D" (custom_metadata.language_tags: true); --no-language-tags of the others
get a prompt asking for no tags (language_tags: false). custom_metadata.segments gives the
language, speaker, source clip, text and start / end (s) of every clip in the new audio.

--task ast (CVCodeSwitchingAST): the same audio, but all the text is in one target language drawn per
example (TARGETS): the translation of each clip (clean AST manifests made from CommonVoice: CoVoST,
CommonVoiceXX2YY, matched by clip; one drawn when there are several), or its transcript when the
clip is in the target language. The clips of an example all have a text in its target (at least one
is translated: two languages at least); a new language is said by a speaker already there
AST_PRESENT_SPEAKER_SWITCH of the time. The targets keep their shares all along: a target whose
multilingual speakers (those with texts in the target in two languages) are used up goes on with
no same-speaker switch; the plan stops when those of the target that has the most are used up (fr).
--language-power < 1 flattens the languages of the audio (drawn by clips left ** power). Prompt: compose_ast_prompts.py,
naming the target or written in it (AST_MENTION), never a source; the language tags are those of
the audio: "<de> Pour survivre... <fr> Grâce à cette victoire...". custom_metadata: target, and per
segment target_text and translated.

Usage:
    python data/generation/generate_cv_codeswitching.py plan
    python data/generation/generate_cv_codeswitching.py plan --task ast && \
        python data/generation/generate_cv_codeswitching.py apply --task ast --jobs 48
    python data/generation/generate_cv_codeswitching.py apply --jobs 48
    # language tags on an existing manifest (audio untouched; the other lines are kept as they are):
    python data/generation/generate_cv_codeswitching.py retag
    # new prompts after a change of the prompt composers (text and audio untouched):
    python data/generation/generate_cv_codeswitching.py reprompt
    # the same as diarization (asr variant, "<S1> <fr> text" per speaker turn), in diarization/:
    PYTHONPATH=/data-local/abert/ssak python data/generation/generate_cv_codeswitching.py diarize
    PYTHONPATH=/data-local/abert/ssak python data/generation/generate_cv_codeswitching.py diarize --task ast
    # a few examples to listen to (+ index.tsv):
    python data/generation/generate_cv_codeswitching.py apply --sample 30 --audio-dir tmp/cvcs_samples \
        --manifest tmp/cvcs_samples/samples.jsonl
"""
import argparse
import csv
import json
import logging
import os
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "data" / "contexts"))
sys.path.insert(0, str(REPO_ROOT / "data" / "processing" / "clean_asr"))
from compose_asr_prompts import DEFAULT_DIR, PromptComposer  # noqa: E402
from compose_ast_prompts import AstPromptComposer  # noqa: E402
from rules import rules as language_rules  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

LANGS = ["fr", "en", "de", "es", "it", "pt", "nl", "ar"]
CV_VERSION = "cv-corpus-22.0-2025-06-20"     # the clips_wav of the clean manifests
N_SEGMENTS = {2: 0.35, 3: 0.30, 4: 0.20, 5: 0.15}
NEW_LANGUAGE = 0.45           # next clip in a language not yet in the example (else one already there)
PRESENT_SPEAKER_REPEAT = 0.5  # a language already there: said by a speaker who already said it in the example
PRESENT_SPEAKER_SWITCH = 0.3  # a new language: said by a speaker already in the example (a multilingual one)
AST_PRESENT_SPEAKER_SWITCH = 0.1   # the same, for CVCodeSwitchingAST
TARGETS = {"fr": 0.40, "en": 0.40, "de": 0.06, "ar": 0.06, "es": 0.02, "it": 0.02, "nl": 0.02, "pt": 0.02}
DIAR_FRENCH_PROMPT = 0.7          # diarization: French prompt share when French is spoken (else English)
DIAR_FRENCH_PROMPT_OTHERS = 0.2   # the same when it is not
AST_MENTION = {"target": 0.8, "implicit": 0.2}    # never the source: the audio has several languages
LANGUAGE_MENTION = {"none": 0.8, "source": 0.2}   # never explicit: the audio has several languages
LANGUAGE_TAGS = 0.5          # share of the examples with the language tags (prompt + text)
NO_LANGUAGE_TAGS = 0.2       # share of the other examples whose prompt asks for no tags (10 % of all)
SR = 16000
VAD_THRESHOLD = 0.5
MARGIN_START, MARGIN_END, FRAME = 0.05, 0.1, 0.02   # kept before / after the speech found by the VAD
TARGET_RMS_DB, PEAK_DB, NOISE_DB = -22.0, -1.0, -70.0
PAUSE = (0.15, 0.8)
BACKGROUND_VAD_THRESHOLD = 0.3     # a noise clip with speech in it is not used (build_nonspeech.py default)
FADE = 0.02


def data_folder():
    return os.environ["DATA_FOLDER"]


# ----------------------------------------------------------------------------- plan

def load_speakers(lang):
    """{clip file stem: client_id} of the CommonVoice validated clips of a language."""
    path = f"{data_folder()}/raw/transcript/multilang/CommonVoice/{CV_VERSION}/{lang}/validated.tsv"
    speakers = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            speakers[os.path.splitext(os.path.basename(row["path"]))[0]] = row["client_id"]
    return speakers


def load_clips():
    """The clips of the clean manifests: lists of (lang, speaker, audio, duration, text, id)."""
    clips = []
    for lang in LANGS:
        speakers = load_speakers(lang)
        path = f"{data_folder()}/nemo/asr/{lang}/clean/CommonVoice/train.jsonl"
        missing = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                audio = next(t for t in row["conversations"] if t["type"] == "audio")
                text = next(t for t in row["conversations"] if t["from"] == "Assistant")["value"].strip()
                speaker = speakers.get(os.path.splitext(os.path.basename(audio["value"]))[0])
                if speaker is None or not text:
                    missing += 1
                    continue
                clips.append((lang, speaker, audio["value"], float(audio["duration"]), text, row["id"]))
        logger.info(f"{lang}: {sum(c[0] == lang for c in clips)} clips ({missing} without speaker or text)")
    return clips


class Pools:
    """The unused clips: by (speaker, language, group), and per (language, group) those of the speakers
    with one language in the group. A group is the target language of CVCodeSwitchingAST (the clips
    with a text in it); CVCodeSwitching has one group, None. A clip can be in several groups: once
    taken, it is used in all of them."""

    def __init__(self, clips, rng, max_per_speaker=None, groups=None):
        """max_per_speaker: at most that many clips of a speaker in a language (the others are not
        used): a few CommonVoice contributors recorded tens of thousands of clips.
        groups: per clip, its groups (default: (None,))."""
        self.clips = clips
        self.groups = groups or [(None,)] * len(clips)
        self.language_power = 1.0    # languages drawn by (clips left) ** language_power
        self.used = np.ones(len(clips), dtype=bool)       # capped-out clips stay "used"
        by_lang = defaultdict(list)
        for i, (lang, speaker, *_) in enumerate(clips):
            by_lang[(speaker, lang)].append(i)
        by_speaker = defaultdict(list)
        for (speaker, lang), ids in by_lang.items():
            rng.shuffle(ids)
            del ids[max_per_speaker or len(ids):]
            self.used[ids] = False
            for i in ids:
                for g in self.groups[i]:
                    by_speaker[(speaker, lang, g)].append(i)
        self.langs_of = defaultdict(set)                  # (speaker, group) -> languages
        for speaker, lang, g in by_speaker:
            self.langs_of[(speaker, g)].add(lang)
        self.by_speaker = by_speaker
        self.count = Counter({key: len(ids) for key, ids in by_speaker.items()})
        self.multi = defaultdict(list)                    # group -> still usable multilingual speakers
        for (speaker, g), langs in self.langs_of.items():
            if len(langs) > 1:
                self.multi[g].append(speaker)
        for speakers in self.multi.values():
            speakers.sort()
            rng.shuffle(speakers)
        self.mono_order = defaultdict(list)               # (language, group) -> clips
        for (speaker, lang, g), ids in by_speaker.items():
            if not self.is_multi(speaker, g):
                self.mono_order[(lang, g)].extend(ids)
        for key in sorted(self.mono_order, key=str):
            rng.shuffle(self.mono_order[key])
        self.mono_left = Counter({key: len(ids) for key, ids in self.mono_order.items()})

    def is_multi(self, speaker, group):
        return len(self.langs_of[(speaker, group)]) > 1

    def langs(self, group):
        return sorted({lang for lang, g in self.mono_order if g == group})

    def take(self, i):
        lang, speaker = self.clips[i][:2]
        self.used[i] = True
        for g in self.groups[i]:
            self.count[(speaker, lang, g)] -= 1
            if not self.is_multi(speaker, g):
                self.mono_left[(lang, g)] -= 1
        return i

    def give_back(self, i):
        lang, speaker = self.clips[i][:2]
        self.used[i] = False
        for g in self.groups[i]:
            self.count[(speaker, lang, g)] += 1
            self.by_speaker[(speaker, lang, g)].append(i)
            if not self.is_multi(speaker, g):
                self.mono_left[(lang, g)] += 1
                self.mono_order[(lang, g)].append(i)

    def of_speaker(self, speaker, lang, group=None):
        """An unused clip of this speaker in this language, or None."""
        ids = self.by_speaker.get((speaker, lang, group))
        while ids:
            i = ids.pop()
            if not self.used[i]:
                return self.take(i)
        return None

    def mono_clip(self, lang, exclude, group=None):
        """An unused clip of a one-language speaker not in `exclude`, or None."""
        ids, skipped, clip = self.mono_order[(lang, group)], [], None
        while ids:
            i = ids.pop()
            if self.used[i]:
                continue
            if self.clips[i][1] in exclude:
                skipped.append(i)
                if len(skipped) > 50:
                    break
                continue
            clip = self.take(i)
            break
        ids.extend(reversed(skipped))
        return clip

    def mono_language(self, rng, exclude=(), group=None):
        """A language with one-language clips left, by their number, or None."""
        langs = [lang for lang in self.langs(group) if self.mono_left[(lang, group)] > 0 and lang not in exclude]
        if not langs:
            return None
        return rng.choices(langs, weights=[self.mono_left[(lang, group)] ** self.language_power for lang in langs])[0]

    def drop_used_up(self, k, group):
        multi = self.multi[group]
        multi[k] = multi[-1]
        multi.pop()

    def multi_for(self, rng, need, lang_of, exclude, group=None, tries=40):
        """(speaker, {language slot: language}) of a multilingual speaker with enough clips for `need`
        ({language slot: number of clips}): the slots already in `lang_of` keep their language, the
        others get languages of the speaker not used in the example yet. None when none is found."""
        taken = set(lang_of.values())
        multi = self.multi[group]
        for _ in range(tries):
            if not multi:
                return None
            k = rng.randrange(len(multi))
            speaker = multi[k]
            left = {lang for lang in self.langs_of[(speaker, group)] if self.count[(speaker, lang, group)] > 0}
            if len(left) < 2:            # used up: no more switch possible for this speaker
                self.drop_used_up(k, group)
                continue
            if speaker in exclude:
                continue
            mapping, ok = {}, True
            for slot, n in need.items():
                if slot in lang_of:
                    ok = ok and self.count[(speaker, lang_of[slot], group)] >= n
                    mapping[slot] = lang_of[slot]
            free = sorted(lang for lang in left if lang not in taken)
            rng.shuffle(free)
            for slot, n in need.items():
                if slot in mapping or not ok:
                    continue
                lang = next((l for l in free if self.count[(speaker, l, group)] >= n), None)
                if lang is None:
                    ok = False
                    break
                free.remove(lang)
                mapping[slot] = lang
            if ok:
                return speaker, mapping
        return None

    def mono_speaker_clips(self, lang, n, exclude, group=None, tries=5):
        """n unused clips of one one-language speaker of `lang` not in `exclude`, or None."""
        for _ in range(tries):
            first = self.mono_clip(lang, exclude, group)
            if first is None:
                return None
            ids = [first]
            speaker = self.clips[first][1]
            while len(ids) < n:
                i = self.of_speaker(speaker, lang, group)
                if i is None:
                    break
                ids.append(i)
            if len(ids) == n:
                return ids
            for i in ids:
                self.give_back(i)
            exclude = set(exclude) | {speaker}
        return None


def draw_pattern(rng, switch=PRESENT_SPEAKER_SWITCH):
    """[(language slot, speaker slot)] per clip: the languages and speakers of an example, drawn as
    NEW_LANGUAGE / PRESENT_SPEAKER_REPEAT / `switch` (PRESENT_SPEAKER_SWITCH) say; at least two
    languages. switch 0: a new language always comes with a new speaker (no multilingual needed)."""
    n = rng.choices(list(N_SEGMENTS), weights=list(N_SEGMENTS.values()))[0]
    while True:
        new = [rng.random() < NEW_LANGUAGE for _ in range(n - 1)]
        if any(new):
            break
    seq, languages, speakers = [(0, 0)], 1, 1
    for is_new in new:
        if is_new:
            lang = languages
            languages += 1
            if switch and rng.random() < switch:
                speaker = rng.randrange(speakers)
            else:
                speaker, speakers = speakers, speakers + 1
        else:
            lang = rng.choice(sorted({l for l, _ in seq}))
            if rng.random() < PRESENT_SPEAKER_REPEAT:
                speaker = rng.choice(sorted({s for l, s in seq if l == lang}))
            else:
                speaker, speakers = speakers, speakers + 1
        seq.append((lang, speaker))
    return seq


def draw_example(pools, rng, max_duration, switch=PRESENT_SPEAKER_SWITCH, group=None):
    """(clip ids, None) of one example, or (None, reason): "multi" when no multilingual speaker
    fits a speaker slot with several languages, "mono" when the one-language clips do not suffice, "long"."""
    seq = draw_pattern(rng, switch)
    need = defaultdict(Counter)                   # speaker slot -> {language slot: clips}
    for lang, speaker in seq:
        need[speaker][lang] += 1
    lang_of, used_speakers, clips_of, taken = {}, set(), defaultdict(list), []
    reason = None
    # the multilingual slots first (the most languages first), then the one-language ones
    for slot in sorted(need, key=lambda s: -len(need[s])):
        if len(need[slot]) > 1:
            found = pools.multi_for(rng, need[slot], lang_of, used_speakers, group)
            if found is None:
                reason = "multi"
                break
            speaker, mapping = found
            lang_of.update(mapping)
            for lang, n in need[slot].items():
                for _ in range(n):
                    i = pools.of_speaker(speaker, lang_of[lang], group)
                    taken.append(i)
                    clips_of[(slot, lang)].append(i)
        else:
            (lang, n), = need[slot].items()
            if lang not in lang_of:
                real = pools.mono_language(rng, exclude=set(lang_of.values()), group=group)
                if real is None:
                    reason = "mono"
                    break
                lang_of[lang] = real
            ids = pools.mono_speaker_clips(lang_of[lang], n, used_speakers, group)
            if ids is None:
                reason = "mono"
                break
            speaker = pools.clips[ids[0]][1]
            taken.extend(ids)
            clips_of[(slot, lang)].extend(ids)
        used_speakers.add(speaker)
    if reason is None and sum(pools.clips[i][3] for i in taken) > max_duration:
        reason = "long"
    if reason:
        for i in taken:
            pools.give_back(i)
        return None, reason
    return [clips_of[(speaker, lang)].pop(0) for lang, speaker in seq], None


def load_translations():
    """{clip file stem: {target language: [translations]}} of the clean AST manifests made from
    CommonVoice (CoVoST, CommonVoiceXX2YY), train only."""
    out = defaultdict(lambda: defaultdict(list))
    root = f"{data_folder()}/nemo/ast"
    for pair in sorted(os.listdir(root)):
        source, target = pair.split("-")
        if source not in LANGS or target not in LANGS:
            continue
        for dataset in sorted(os.listdir(f"{root}/{pair}/clean")):
            path = f"{root}/{pair}/clean/{dataset}/train.jsonl"
            if not (dataset == "CoVoST" or dataset.startswith("CommonVoice")) or not os.path.exists(path):
                continue
            n = 0
            with open(path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    audio = next(t for t in row["conversations"] if t["type"] == "audio")["value"]
                    text = next(t for t in row["conversations"] if t["from"] == "Assistant")["value"].strip()
                    if text:
                        texts = out[os.path.splitext(os.path.basename(audio))[0]][target]
                        if text not in texts:
                            texts.append(text)
                            n += 1
            logger.info(f"{pair} {dataset}: {n} translations")
    return out


def ast_texts(clips):
    """Per clip, {target language: [texts]}: its transcript in its language, its translations in the others."""
    translations = load_translations()
    texts = []
    for lang, _, audio, _, text, _ in clips:
        texts.append({lang: [text], **translations.get(os.path.splitext(os.path.basename(audio))[0], {})})
    return texts


def plan(args):
    rng = random.Random(args.seed)
    clips = load_clips()
    ast = args.task == "ast"
    texts = ast_texts(clips) if ast else None
    groups = [tuple(sorted(t)) for t in texts] if ast else None
    pools = Pools(clips, rng, args.max_per_speaker, groups)
    pools.language_power = args.language_power
    targets = dict(TARGETS) if ast else {None: 1.0}
    switch = dict.fromkeys(targets, AST_PRESENT_SPEAKER_SWITCH if ast else PRESENT_SPEAKER_SWITCH)
    # the plan stops when the target with the most multilingual speakers has used them up
    lead = max(targets, key=lambda g: len(pools.multi[g]))
    for g in targets:
        logger.info(f"target {g}: {len(pools.multi[g])} multilingual speakers, one-language clips "
                    f"{ {l: pools.mono_left[(l, g)] for l in pools.langs(g)} }")
    stats, fails, examples = Counter(), Counter(), 0
    per_n, per_target = defaultdict(Counter), Counter()
    prefix = "cvcsast" if ast else "cvcs"
    os.makedirs(os.path.dirname(os.path.abspath(args.plan)), exist_ok=True)
    with open(args.plan, "w", encoding="utf-8") as f:
        while targets and (not args.max_examples or examples < args.max_examples):
            target = weighted_choice(rng, targets)
            if fails[(target, "mono_in_a_row")] >= 2000:
                logger.info(f"target {target}: stops after {per_target[target]} examples (clips used up)")
                del targets[target]
                continue
            if switch[target] and (not pools.multi[target] or fails[(target, "multi_in_a_row")] >= 500):
                if target == lead and args.after_multi == "stop":
                    logger.info(f"target {target}: multilingual speakers used up after {per_target[target]} examples: stop")
                    break
                logger.info(f"target {target}: multilingual speakers used up after {per_target[target]} examples: "
                            f"no more same-speaker switches")
                switch[target] = 0
            ids, reason = draw_example(pools, rng, args.max_duration, switch[target], target)
            if ids is None:
                fails[reason] += 1
                fails[(target, f"{reason}_in_a_row")] += 1
                continue
            fails[(target, "mono_in_a_row")] = fails[(target, "multi_in_a_row")] = 0
            segs = [clips[i] for i in ids]
            for k, (a, b) in enumerate(zip(segs, segs[1:])):
                new_lang = b[0] not in {s[0] for s in segs[:k + 1]}
                present = b[1] in {s[1] for s in segs[:k + 1]}
                stats[("new_language" if new_lang else "present_language")
                      + ("_present_speaker" if present else "_new_speaker")] += 1
            per_n[len(ids)][len({s[1] for s in segs})] += 1
            per_target[target] += 1
            stats[f"langs={len({s[0] for s in segs})}"] += 1
            line = {"id": f"{prefix}_{examples:07d}",
                    "segments": [{"lang": s[0], "speaker": s[1], "audio": s[2], "duration": s[3], "text": s[4],
                                  "source_id": s[5]} for s in segs]}
            if ast:
                line["target"] = target
                for seg, i in zip(line["segments"], ids):
                    seg["target_text"] = rng.choice(texts[i][target])
                    seg["translated"] = seg["lang"] != target
                stats["native_clips"] += sum(not s["translated"] for s in line["segments"])
                stats["clips"] += len(ids)
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            examples += 1
            if examples % 50000 == 0:
                logger.info(f"{examples} examples, multilingual speakers left "
                            f"{ {g: len(pools.multi[g]) for g in targets} }")
    fails = {k if isinstance(k, str) else ".".join(map(str, k)): v for k, v in fails.items()
             if isinstance(k, str) or not k[1].endswith("_in_a_row")}
    logger.info(f"{examples} examples -> {args.plan}; failed draws {fails}")
    if ast:
        logger.info("targets: " + ", ".join(f"{g} {n} ({n / max(examples, 1):.1%})" for g, n in per_target.most_common())
                    + f"; clips in the target language {stats['native_clips'] / max(stats['clips'], 1):.1%}")
    new = stats["new_language_present_speaker"] + stats["new_language_new_speaker"]
    old = stats["present_language_present_speaker"] + stats["present_language_new_speaker"]
    logger.info(f"new language: {new}, by a speaker already there {stats['new_language_present_speaker'] / max(new, 1):.1%}; "
                f"language already there: {old}, by a speaker who said it {stats['present_language_present_speaker'] / max(old, 1):.1%}")
    logger.info("languages: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items()) if k.startswith("langs=")))
    for n in sorted(per_n):
        total = sum(per_n[n].values())
        logger.info(f"{n} clips: {total} examples, speakers " +
                    ", ".join(f"{k}: {v / total:.1%}" for k, v in sorted(per_n[n].items())))


def weighted_choice(rng, weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


# ----------------------------------------------------------------------------- apply

def db(x):
    return 10 ** (x / 20)


_vad = {}


def init_worker(noise_pools=None):
    """The VAD, and the background noise pools of build_nonspeech.py (its worker state)."""
    if noise_pools:
        import build_nonspeech
        build_nonspeech._init(noise_pools, BACKGROUND_VAD_THRESHOLD)
        _vad["model"] = build_nonspeech._w["vad"]
        return
    import torch
    from silero_vad import load_silero_vad
    torch.set_num_threads(1)
    _vad["model"] = load_silero_vad()


def noise_pools():
    """The noise backgrounds of build_nonspeech.py: Clotho (captions without voices) and the
    distant_noises files of -50 dBFS and over, uniformly over the files."""
    import build_nonspeech as bn
    clotho, distant = bn.pool_clotho(), bn.distant_noises(-50, 1)
    n = len(clotho) + len(distant)
    return {"noise": [("clotho", clotho, len(clotho) / n), ("distant_noises", distant, len(distant) / n)]}


def add_background(out, speech_rms, snr, seed):
    """`out` with one noise clip under all of it (pauses too) at `snr` dB under the speech RMS."""
    import build_nonspeech as bn
    clip, info, _ = bn.draw_clip("noise", len(out) / SR, random.Random(seed))
    clip = bn.tile(clip, len(out))
    clip = clip * (speech_rms / (np.sqrt(np.mean(clip ** 2)) + 1e-9) / db(snr))
    fade = min(int(FADE * SR), len(clip) // 2)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    clip[:fade] *= ramp
    clip[-fade:] *= ramp[::-1]
    out = out + clip.astype(np.float32)
    peak = np.abs(out).max()
    if peak > db(PEAK_DB):
        out = out * (db(PEAK_DB) / peak)
    return out, {**info, "snr_db": round(snr, 1)}


def speech_bounds(audio):
    """(start, end) samples of the speech (Silero VAD), None when it finds none. A click of the
    recorder at the start / end of a CommonVoice clip is no speech: it is left out."""
    import torch
    from silero_vad import get_speech_timestamps
    if "model" not in _vad:
        init_worker()
    speech = get_speech_timestamps(torch.from_numpy(audio), _vad["model"], threshold=VAD_THRESHOLD,
                                   sampling_rate=SR, min_speech_duration_ms=100, speech_pad_ms=0)
    if not speech:
        return None
    return speech[0]["start"], speech[-1]["end"]


def trim_and_level(audio):
    """The speech of the clip (VAD, MARGIN_START / MARGIN_END kept), at TARGET_RMS_DB, with fades."""
    bounds = speech_bounds(audio)
    if bounds is None:
        raise ValueError("no speech found")
    start = max(0, bounds[0] - int(MARGIN_START * SR))
    end = min(len(audio), bounds[1] + int(MARGIN_END * SR))
    audio = audio[start:end].astype(np.float32)
    frame = int(FRAME * SR)
    n = len(audio) // frame
    energy = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12) if n else np.array([1e-6])
    level = 20 * np.log10(energy)
    speech = energy[level > level.max() - 30]          # the RMS of the speech frames, not of the pauses
    audio = audio * (db(TARGET_RMS_DB) / max(np.sqrt(np.mean(speech ** 2)), 1e-6))
    peak = np.abs(audio).max()
    if peak > db(PEAK_DB):
        audio = audio * (db(PEAK_DB) / peak)
    fade = min(int(FADE * SR), len(audio) // 2)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        audio[:fade] *= ramp
        audio[-fade:] *= ramp[::-1]
    return audio


def build(task):
    """(manifest line, None) or (None, error) for one plan line."""
    line, out_path, fmt, seed, snr = task
    rng = np.random.default_rng(seed)
    try:
        parts, segments, t = [], [], 0.0
        for k, seg in enumerate(line["segments"]):
            audio, sr = sf.read(seg["audio"], dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SR:
                raise ValueError(f"{seg['audio']}: {sr} Hz")
            if k:
                pause = rng.normal(0, db(NOISE_DB), int(rng.uniform(*PAUSE) * SR)).astype(np.float32)
                parts.append(pause)
                t += len(pause) / SR
            audio = trim_and_level(audio)
            parts.append(audio)
            segments.append({"lang": seg["lang"], "speaker": seg["speaker"][:16], "source_id": seg["source_id"],
                             "source_audio": seg["audio"], "start": round(t, 3), "end": round(t + len(audio) / SR, 3),
                             "text": seg["text"],
                             **{k: seg[k] for k in ("target_text", "translated") if k in seg}})
            t += len(audio) / SR
        out = np.concatenate(parts)
        background = None
        if snr is not None:
            speech = np.concatenate(parts[::2])
            out, background = add_background(out, np.sqrt(np.mean(speech ** 2)), snr, seed)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        sf.write(out_path, out, SR, format=fmt.upper(), subtype="PCM_16")
        key = "target_text" if "target" in line else "text"
        return {"id": line["id"], "audio": str(out_path), "duration": round(len(out) / SR, 3), "target": line.get("target"),
                "text": " ".join(s[key] for s in segments), "segments": segments, "background": background}, None
    except Exception as e:  # noqa: BLE001 - one bad clip must not stop the run
        return None, f"{line['id']}: {e}"


class Prompts:
    """A composer per language (hesitations from conf/rules.yaml of clean_asr)."""

    def __init__(self):
        self.composers = {}

    def compose(self, rng, lang, language_tags=None):
        if lang not in self.composers:
            hesitations = list(language_rules(lang).get("disfluencies", {}).get("hesitations") or {})
            self.composers[lang] = PromptComposer(DEFAULT_DIR, lang, hesitations, language_mention=LANGUAGE_MENTION,
                                                  foreign_language_mention=LANGUAGE_MENTION)
        composer = self.composers[lang]
        weights = composer.instruction_languages
        instruction = rng.choices(list(weights), weights=list(weights.values()))[0]
        return composer.compose(rng, instruction_language=instruction, language_tags=language_tags)


class AstPrompts:
    """CVCodeSwitchingAST prompts (compose_ast_prompts.py): they name the target or are written in it
    (implicit), never a source; the instruction languages are those of a pair (a source of the
    example drawn, the target)."""

    def __init__(self):
        self.composers = {}

    def compose(self, rng, target, langs, language_tags=None):
        sources = sorted(set(langs) - {target})
        source = rng.choice(sources)
        if (source, target) not in self.composers:
            self.composers[(source, target)] = AstPromptComposer(DEFAULT_DIR, source, target, mention=AST_MENTION)
        return self.composers[(source, target)].compose(rng, language_tags=language_tags)


def tagged_text(segments, key="text"):
    """The text with the language tag of the audio before the first clip and at each language change."""
    words, prev = [], None
    for seg in segments:
        words.append(seg[key] if seg["lang"] == prev else f"<{seg['lang']}> {seg[key]}")
        prev = seg["lang"]
    return " ".join(words)


def draw_language_tags(rng, args):
    """True (tags), False (prompt asking for none) or None (not mentioned)."""
    if rng.random() < args.language_tags:
        return True
    return False if rng.random() < args.no_language_tags else None


def retag(args):
    """Language tags on --language-tags of the lines of an existing manifest (drawn per line id): a new
    prompt asking for them and the tagged text; --no-language-tags of the others get a new prompt
    asking for none; the rest (and the audio) are left as they are."""
    prompts, tagged, negative, total = Prompts(), 0, 0, 0
    tmp = f"{args.manifest}.tmp"
    with open(args.manifest, encoding="utf-8") as f, open(tmp, "w", encoding="utf-8") as out:
        for line in f:
            row = json.loads(line)
            total += 1
            md = row["custom_metadata"]
            rng = random.Random(f"{args.seed}.{row['id']}.language_tags")
            tags = md.get("language_tags", draw_language_tags(rng, args))
            if tags is not None and "language_tags" not in md:
                prompt, _, answer = row["conversations"]
                prompt["value"] = prompts.compose(rng, rng.choice(md["languages"]), language_tags=tags)
                if tags:
                    answer["value"] = tagged_text(md["segments"])
                md["language_tags"] = tags
            tagged += tags is True
            negative += tags is False
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, args.manifest)
    logger.info(f"{tagged}/{total} lines with language tags, {negative} asking for none -> {args.manifest} "
                f"(rebuild its lhotse .idx / shards)")


def diar_turns(segments, key="text"):
    """The speaker turns of an example: the clips in a row of one speaker make one turn, with one
    span per clip (a language switch inside a turn gets its tag mid-turn); speakers numbered by
    order of first appearance."""
    numbers, turns = {}, []
    for seg in segments:
        n = numbers.setdefault(seg["speaker"], len(numbers) + 1)
        if turns and turns[-1]["n"] == n:
            turns[-1]["spans"].append({"lang": seg["lang"], "text": seg[key]})
            turns[-1]["e"] = seg["end"]
        else:
            turns.append({"n": n, "s": seg["start"], "e": seg["end"],
                          "spans": [{"lang": seg["lang"], "text": seg[key]}]})
    for turn in turns:
        turn["text"] = " ".join(span["text"] for span in turn["spans"])
    return turns


def add_speaker_suffix(rng, prompt, suffixes):
    """`prompt` with one of `suffixes` (drawn uniformly): a clause goes after a comma, before the final
    punctuation of the prompt ("Traduis en anglais, en le séparant par locuteur."), a sentence after it.
    A prompt not ending with . ? or ! (a "key: value" line) gets a sentence."""
    body = prompt.rstrip()
    clauses = suffixes["clauses"] if body[-1:] in (".", "?", "!") else []
    kind, suffix = rng.choice([("clause", c) for c in clauses] + [("sentence", c) for c in suffixes["sentences"]])
    if kind == "sentence":
        return f"{body} {suffix}" if body[-1:] in (".", "?", "!") else f"{body}. {suffix}"
    head, end = body[:-1], body[-1]
    space = " " if head.endswith(" ") else ""          # French spacing before ? and !
    return f"{head.rstrip()}, {suffix}{space}{end}"


def diarize(args):
    """The CVCodeSwitching manifest as diarization (asr variant, clean format of prompts_diarization.py:
    one "<S1> text" line per speaker turn), same audio: --diar-manifest. The language tags are those
    of the line (custom_metadata.language_tags): tags at each language change, mid-turn included,
    or a prompt asking for none. Prompt: a generic diarization prompt (diarization_prompts.json),
    in French when French is spoken DIAR_FRENCH_PROMPT of the time, else in English
    (DIAR_FRENCH_PROMPT_OTHERS in French).
    --task ast: the CVCodeSwitchingAST manifest, the turns in the target language (target_text); the
    prompt is a translation prompt (compose_ast_prompts.py, in French or English as above, French
    counted as spoken when it is the target; naming the target, or implicit when the target is the
    language of the prompt) with a `translation_speaker_suffixes` clause or sentence of
    diarization_prompts.json (add_speaker_suffix), then the language tag one."""
    sys.path.insert(0, str(REPO_ROOT / "data" / "datasets2nemo"))
    import prompts_diarization as pd   # needs ssak (PYTHONPATH)
    os.makedirs(os.path.dirname(os.path.abspath(args.diar_manifest)), exist_ok=True)
    ast = args.task == "ast"
    composers = {}
    counts = Counter()
    with open(args.manifest, encoding="utf-8") as f, open(args.diar_manifest, "w", encoding="utf-8") as out:
        for line in f:
            row = json.loads(line)
            md = row["custom_metadata"]
            rng = random.Random(f"{args.seed}.{row['id']}.diarization")
            spoken = set(md["languages"]) | ({md["target"]} if ast else set())
            share = DIAR_FRENCH_PROMPT if "fr" in spoken else DIAR_FRENCH_PROMPT_OTHERS
            language = "fr" if rng.random() < share else "en"
            turns = diar_turns(md["segments"], "target_text" if ast else "text")
            tags = md.get("language_tags")
            if tags:
                turns, _ = pd.language_tag_segs(turns, "asr", pd.CLEAN_FORMAT, None, row["id"], ratio=1.0)
            if ast:
                target = md["target"]
                source = rng.choice(sorted(set(md["languages"]) - {target}))
                mention = AST_MENTION if target == language else {"target": 1.0}
                key = (source, target, language)
                if key not in composers:
                    composers[key] = AstPromptComposer(DEFAULT_DIR, source, target, instruction_languages={language: 1.0},
                                                       mention=mention)
                prompt = composers[key].compose(rng, instruction_language=language)
                prompt = add_speaker_suffix(rng, prompt, pd._DIAR_PROMPTS[language]["translation_speaker_suffixes"])
            else:
                prompt = rng.choice(pd._prompts_for(language, "asr", pd.CLEAN_FORMAT, "generic"))
            if tags is not None:
                examples = ", ".join(f"<{l}>" for l in rng.sample(pd.LANGUAGE_TAG_EXAMPLES, rng.randint(1, 2)))
                prompt += " " + rng.choice(pd._language_tag_suffixes_for(language, tags)).replace("{ex}", examples)
            audio = row["conversations"][1]
            diar = {
                "id": f"{row['id']}_diar",
                "dataset_name": f"{row['dataset_name']}_diarization",
                "conversations": [{"from": "User", "value": prompt, "type": "text"}, audio,
                                  {"from": "Assistant", "value": pd.CLEAN_FORMATS["asr"][pd.CLEAN_FORMAT]["render"](turns, None),
                                   "type": "text"}],
                "custom_metadata": {"variant": "asr", "format": pd.CLEAN_FORMAT, "prompt_style": "generic",
                                    "languages": md["languages"], **({"target": md["target"]} if ast else {}),
                                    "speakers": len({t["n"] for t in turns}),
                                    **({"language_tags": tags} if tags is not None else {})},
            }
            out.write(json.dumps(diar, ensure_ascii=False) + "\n")
            counts["lines"] += 1
            counts[f"tags={tags}"] += 1
            counts[f"prompt={language}"] += 1
    logger.info(f"{dict(counts)} -> {args.diar_manifest} (rebuild its lhotse .idx / shards)")


def reprompt(args):
    """New prompts on an existing manifest (drawn per line id, with the line's language_tags): after a
    change of the prompt composers; the texts and the audio are left as they are."""
    ast = args.task == "ast"
    prompts, total = (AstPrompts() if ast else Prompts()), 0
    tmp = f"{args.manifest}.tmp"
    with open(args.manifest, encoding="utf-8") as f, open(tmp, "w", encoding="utf-8") as out:
        for line in f:
            row = json.loads(line)
            md = row["custom_metadata"]
            rng = random.Random(f"{args.seed}.{row['id']}.prompt")
            tags = md.get("language_tags")
            if ast:
                prompt = prompts.compose(rng, md["target"], md["languages"], language_tags=tags)
            else:
                prompt = prompts.compose(rng, rng.choice(md["languages"]), language_tags=tags)
            row["conversations"][0]["value"] = prompt
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            total += 1
    os.replace(tmp, args.manifest)
    logger.info(f"{total} new prompts -> {args.manifest} (rebuild its lhotse .idx / shards)")


def apply(args):
    with open(args.plan, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    rng = random.Random(args.seed)
    if args.sample:
        lines = rng.sample(lines, min(args.sample, len(lines)))
    audio_dir = Path(args.audio_dir)
    tasks = [(line, audio_dir / line["id"][-7:-4] / f"{line['id']}.{args.format}", args.format, args.seed + i,
              rng.uniform(args.min_snr, args.max_snr) if rng.random() < args.background else None)
             for i, line in enumerate(lines)]
    pools = noise_pools() if args.background > 0 else None
    ast = args.task == "ast"
    prompts = AstPrompts() if ast else Prompts()
    os.makedirs(os.path.dirname(os.path.abspath(args.manifest)), exist_ok=True)
    errors, done, hours = 0, 0, 0.0
    with Pool(args.jobs, initializer=init_worker, initargs=(pools,)) as pool, open(args.manifest, "w", encoding="utf-8") as f:
        for result, error in pool.imap(build, tasks, chunksize=64):
            if error:
                errors += 1
                if errors <= 20:
                    logger.warning(error)
                continue
            langs = [s["lang"] for s in result["segments"]]
            tags = draw_language_tags(rng, args)
            if ast:
                prompt = prompts.compose(rng, result["target"], langs, language_tags=tags)
            else:
                prompt = prompts.compose(rng, rng.choice(langs), language_tags=tags)
            key = "target_text" if ast else "text"
            row = {
                "id": result["id"],
                "dataset_name": "CVCodeSwitchingAST" if ast else "CVCodeSwitching",
                "conversations": [
                    {"from": "User", "value": prompt, "type": "text"},
                    {"from": "User", "value": result["audio"], "type": "audio", "duration": result["duration"]},
                    {"from": "Assistant", "value": tagged_text(result["segments"], key) if tags else result["text"],
                     "type": "text"},
                ],
                "custom_metadata": {"languages": langs, **({"target": result["target"]} if ast else {}),
                                    "segments": result["segments"],
                                    **({"language_tags": tags} if tags is not None else {}),
                                    **({"background": result["background"]} if result["background"] else {})},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            hours += result["duration"] / 3600
            if done % 50000 == 0:
                logger.info(f"{done}/{len(tasks)} examples, {hours:.0f} h")
    logger.info(f"{done} examples, {hours:.1f} h -> {args.manifest} ({errors} errors)")
    if args.sample:
        with open(audio_dir / "index.tsv", "w", encoding="utf-8") as idx, open(args.manifest, encoding="utf-8") as f:
            idx.write("audio\tduration\tlanguages\tspeakers\tbackground\tprompt\ttext\n")
            for line in f:
                row = json.loads(line)
                segs = row["custom_metadata"]["segments"]
                speakers = "-".join(chr(65 + sorted({s["speaker"] for s in segs}, key=[s["speaker"] for s in segs].index)
                                        .index(s["speaker"])) for s in segs)
                idx.write("\t".join([row["conversations"][1]["value"], str(row["conversations"][1]["duration"]),
                                     "-".join(s["lang"] for s in segs), speakers,
                                     (lambda b: f"{b['source']} {b['snr_db']} dB" if b else "-")(
                                         row["custom_metadata"].get("background")),
                                     row["conversations"][0]["value"].replace("\n", " / "),
                                     row["conversations"][2]["value"]]) + "\n")
        logger.info(f"index: {audio_dir / 'index.tsv'}")


def main():
    default_root = "$DATA_FOLDER"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["plan", "apply", "retag", "reprompt", "diarize"])
    p.add_argument("--task", choices=["asr", "ast"], default="asr",
                   help="asr: CVCodeSwitching (transcripts); ast: CVCodeSwitchingAST (all the text in one target language)")
    p.add_argument("--plan", default=None,
                   help=f"plan JSONL (default: {default_root}/nemo/misc/codeswitching/<CVCodeSwitching|CVCodeSwitchingAST>/plan.jsonl)")
    p.add_argument("--manifest", default=None,
                   help=f"output manifest (default: {default_root}/nemo/misc/codeswitching/<name>/train.jsonl)")
    p.add_argument("--diar-manifest", default=None,
                   help="diarize: output (default: <manifest dir>/diarization/train.jsonl)")
    p.add_argument("--audio-dir", default=None,
                   help=f"output audio (default: {default_root}/converted_audios/transcript/multilang/<name>)")
    p.add_argument("--format", default="flac", choices=["flac", "wav"])
    p.add_argument("--max-duration", type=float, default=40.0, help="max raw duration of an example (s)")
    p.add_argument("--after-multi", choices=["stop", "continue"], default="stop",
                   help="plan: when the multilingual speakers are used up, stop or go on without same-speaker switches")
    p.add_argument("--language-power", type=float, default=1.0,
                   help="plan: the languages of the one-language clips drawn by (clips left) ** this (default: %(default)s)")
    p.add_argument("--max-examples", type=int, default=0, help="plan: at most N examples (0: no limit)")
    p.add_argument("--max-per-speaker", type=int, default=500,
                   help="plan: at most N clips of a speaker in a language (0: no limit)")
    p.add_argument("--background", type=float, default=0.5,
                   help="apply: share of the examples with one noise background under all the audio")
    p.add_argument("--min-snr", type=float, default=5.0, help="apply: background SNR range (dB under the speech)")
    p.add_argument("--max-snr", type=float, default=50.0)
    p.add_argument("--language-tags", type=float, default=LANGUAGE_TAGS,
                   help="apply / retag: share of the examples with the language tags (default: %(default)s)")
    p.add_argument("--no-language-tags", type=float, default=NO_LANGUAGE_TAGS,
                   help="apply / retag: share of the other examples asking for no tags (default: %(default)s)")
    p.add_argument("--sample", type=int, default=0, help="apply: only N random examples of the plan, plus an index.tsv")
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    name = "CVCodeSwitchingAST" if args.task == "ast" else "CVCodeSwitching"
    if args.task == "ast" and args.mode == "retag":
        p.error(f"{args.mode}: CVCodeSwitching only")
    out = f"{data_folder()}/nemo/misc/codeswitching/{name}"
    args.plan = args.plan or f"{out}/plan.jsonl"
    args.manifest = args.manifest or f"{out}/train.jsonl"
    args.audio_dir = args.audio_dir or f"{data_folder()}/converted_audios/transcript/multilang/{name}"
    args.diar_manifest = args.diar_manifest or f"{os.path.dirname(args.manifest)}/diarization/train.jsonl"
    {"plan": plan, "apply": apply, "retag": retag, "reprompt": reprompt, "diarize": diarize}[args.mode](args)


if __name__ == "__main__":
    main()
