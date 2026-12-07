"""formatted/ of VoxCeleb as diarization (<no_text>: speakers and timestamps only): 2-5 VoxCeleb clips glued
into one audio, the speakers and their times as the answer.

    raw/misc/en/VoxCeleb{1,2}/<split>/<wav|aac>/<speaker>/<video>/<utt>.wav
        -> converted_audios/misc/multilang/VoxCeleb_diarization/<split>/<NNN>/<id>.flac
        -> nemo/misc/multilang/formatted/VoxCeleb/full/<split>_digits.jsonl
    then render_formatted.py nemo/misc/multilang/formatted/VoxCeleb -> rendered/

VoxCeleb has no transcript and no language: a full line is "<S1> [0.00] [9.54]" per turn
(custom.transcript false: kv_render renders the timestamps only), language mul.

A line: N clips (uniform in 2-5); the first speaker is new, each next clip is a speaker already in
the line PRESENT of the time, else a new one. A speaker who comes back speaks a clip of a video
of theirs not yet in the line when there is one: a change of channel is not a change of speaker.
Consecutive clips of one speaker are one turn; speakers are numbered in order of appearance.
The audio is glued by data/generation/audio_concat.py, as CVCodeSwitching: each clip cut to its
speech and set to one level (the loudness of a recording does not tell the speaker), a clip with no
audible speech replaced by another of the speaker (TRIES), low-noise pauses in between and, BACKGROUND
of the lines, one noise under the whole audio at audio_concat.SNR dB (it hides the change of
recording at each junction). A line is at most MAX_DURATION s (a clip that would pass it is not
added, the line stops there when it has 2 clips).

Speakers: train and dev from VoxCeleb1 dev + VoxCeleb2 dev, the dev speakers those of the former
pairs manifest (context/VoxCeleb/chat/dev.jsonl), the others train; test from VoxCeleb1 test +
VoxCeleb2 test. Every line is seeded by its split and index: the same output on every run.

    python data/processing/clean_asr/build_formatted_speaker.py [--splits train dev test] [--workers 32] [--overwrite]
"""
import argparse
import json
import os
import random
import re
import sys
import zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np
from tqdm import tqdm

import clean_asr as C

sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "generation"))
import audio_concat as AC  # noqa: E402

DATA = os.environ["DATA_FOLDER"]
RAW = os.path.join(DATA, "raw", "misc", "en")
ROOT = os.path.join(DATA, "nemo", "misc", "multilang")
AUDIO_DIR = os.path.join(DATA, "converted_audios", "misc", "multilang", "VoxCeleb_diarization")
SOURCES = {"dev": [("VoxCeleb2", "dev", "aac"), ("VoxCeleb1", "dev", "wav")],
           "test": [("VoxCeleb2", "test", "aac"), ("VoxCeleb1", "test", "wav")]}
LINES = {"train": 200000, "dev": 5000, "test": 20000}
SPEAKER_RE = re.compile(r"(id\d{5})_")
SR = AC.SR
N_CLIPS = (2, 5)
PRESENT = 0.30
BACKGROUND = 0.5
TRIES = 5
MAX_DURATION = 90.0

INDEX = None                        # {speaker: {video: [path]}} of the split, for the workers


def index_audio(sources):
    index = {}
    for tag, split, sub in sources:
        base = os.path.join(RAW, tag, split, sub)
        for spk in tqdm(sorted(os.listdir(base)), desc=f"index {tag}/{split}", unit="spk"):
            for vid in os.scandir(os.path.join(base, spk)):
                if not vid.is_dir():
                    continue
                clips = sorted(f.path for f in os.scandir(vid.path)
                               if f.name.endswith(".wav") and f.name != "combined.wav")
                if clips:
                    index.setdefault(spk, {})[vid.name] = clips
    return index


def split_index(split):
    if split == "test":
        return index_audio(SOURCES["test"])
    index = index_audio(SOURCES["dev"])
    dev = set()
    for line in open(os.path.join(ROOT, "context", "VoxCeleb", "chat", "dev.jsonl"), encoding="utf-8"):
        dev.update(SPEAKER_RE.findall(json.loads(line)["id"]))
    return {s: v for s, v in index.items() if (s in dev) == (split == "dev")}


def init(index, pools):
    global INDEX, SPEAKERS
    INDEX = index
    SPEAKERS = sorted(index)
    AC.init_worker(pools)


def pick(rng, spk, used):
    """A clip of the speaker not in the line, from a video of theirs not in it when there is one."""
    videos = INDEX[spk]
    fresh = [v for v in sorted(videos) if not any(c in used for c in videos[v])]
    for pool in (fresh, sorted(videos)):
        clips = [c for v in pool for c in videos[v] if c not in used]
        if clips:
            return rng.choice(clips)
    return None


def build_line(job):
    split, i = job
    rng = random.Random(f"voxceleb_diar|{split}|{i}")
    seed = zlib.crc32(f"voxceleb_diar|{split}|{i}".encode())
    np_rng = np.random.default_rng(seed)
    uid = f"voxceleb_diar_{split}_{i:06d}"
    out_path = os.path.join(AUDIO_DIR, split, f"{i // 1000:03d}", uid + ".flac")
    n = rng.randint(*N_CLIPS)
    snr = rng.uniform(*AC.SNR) if rng.random() < BACKGROUND else None
    order, used, parts, pauses, segs, total, rejected = [], set(), [], [], [], 0, 0
    for k in range(n):
        if order and rng.random() < PRESENT:
            spk = rng.choice(order)
        else:
            spk = rng.choice(SPEAKERS)
            while spk in order:
                spk = rng.choice(SPEAKERS)
        audio = None
        for _ in range(TRIES):
            clip = pick(rng, spk, used)
            if clip is None:
                break
            used.add(clip)
            audio = AC.prepare(AC.read(clip))
            if audio is not None:
                break
            rejected += 1
        if audio is None:
            continue
        pause = AC.pause_length(np_rng) if parts else 0
        if (total + pause + len(audio)) / SR > MAX_DURATION:
            if len(parts) >= 2:
                break
            continue
        if parts:
            pauses.append(pause)
        parts.append(audio)
        total += pause + len(audio)
        if spk not in order:
            order.append(spk)
        segs.append((spk, clip))
    if len(parts) < 2:
        return None
    out, bounds, background = AC.join(parts, np_rng, snr, seed, pauses=pauses)
    AC.write(out_path, out)
    turns = []
    for (spk, _), (start, end) in zip(segs, bounds):
        label = f"<S{order.index(spk) + 1}>"
        if turns and turns[-1][0] == label:
            turns[-1][2] = end
        else:
            turns.append([label, start, end])
    text = "\n".join(f"{label} [{s:.2f}] [{e:.2f}]" for label, s, e in turns)
    return {"id": uid,
            "conversations": [{"from": "User", "value": out_path, "type": "audio", "duration": round(len(out) / SR, 3)},
                              {"from": "Assistant", "value": text, "type": "text"}],
            "custom": {"dataset_name": "VoxCeleb_diarization", "language": "mul", "diarization": True,
                       "transcript": False, "inline_tags": False, "events": False, "hesitations": False,
                       "numbers": "none", "case": "cased_punct", "speakers": order,
                       "clips": [os.path.relpath(c, RAW) for _, c in segs], "inaudible_clips": rejected,
                       **({"background": background} if background else {})}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=list(LINES))
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    full_dir = os.path.join(ROOT, "formatted", "VoxCeleb", "full")
    os.makedirs(full_dir, exist_ok=True)
    for split in args.splits:
        path = os.path.join(full_dir, f"{split}_digits.jsonl")
        if os.path.exists(path) and not args.overwrite:
            print(f"skip {split}: {path} exists (use --overwrite)")
            continue
        index = split_index(split)
        pools = AC.noise_pools() if BACKGROUND > 0 else None
        print(f"{split}: {len(index)} speakers, {sum(len(c) for v in index.values() for c in v.values())} clips")
        stats = Counter()
        with Pool(args.workers, initializer=init, initargs=(index, pools)) as pool, \
                open(path + ".tmp", "w", encoding="utf-8") as f:
            for rec in tqdm(pool.imap(build_line, [(split, i) for i in range(LINES[split])], chunksize=16),
                            total=LINES[split], desc=split):
                if rec is None:
                    stats["rejected"] += 1
                    continue
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["kept"] += 1
                stats[f"clips={len(rec['custom']['clips'])}"] += 1
                stats[f"speakers={len(rec['custom']['speakers'])}"] += 1
                stats["hours"] += rec["conversations"][0]["duration"] / 3600
                stats["background"] += "background" in rec["custom"]
                stats["inaudible clips"] += rec["custom"]["inaudible_clips"]
        os.replace(path + ".tmp", path)
        stats["hours"] = round(stats["hours"], 1)
        json.dump(dict(stats), open(os.path.join(full_dir, f"{split}_stats.json"), "w"), indent=1)
        print(f"{split}: {dict(sorted(stats.items()))}")


if __name__ == "__main__":
    main()
