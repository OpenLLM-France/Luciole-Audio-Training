"""Build the _nonspeech inputs: the [silence] lines of build_silence.py plus [noise] and [music] lines,
speech segments of the same manifest mixed with sounds or music.

For each clean/<Dataset>/intermediate/<name>_silence.jsonl, the speech input it was built from
(clean/<Dataset>/intermediate/<name>.jsonl, else context/<Dataset>/<name>.jsonl) gives segments
(1.5 to 12 s, 2 words or more), drawn without replacement while there are enough, for lines of
seven kinds in equal shares:

    alone    a sound/music clip alone (1.5 to 40 s)            "[music]"
    before   clip (1.5 to 15 s), then a speech segment        "[music] <text>"
    after    a speech segment, then a clip (1.5 to 15 s)      "<text> [music]"
    around   clip, speech segment, clip (1.5 to 15 s each,    "[music] <text> [music]"
             same clip going on)
    between  two consecutive segments of a recording, a clip  "<text 1> [music] <text 2>"
             (1.5 to 5 s) in between
    sparse   a short segment (1 to 3 words, 0.3 to 2 s) at a  "[music] <text> [music]"
             random place in 10 to 40 s of clip: a recording
             almost empty, where the model must not loop or make text up
    chain    2 or 3 consecutive segments of a recording       "[music] <text 1> [music] <text 2>"
             (0.3 to 12 s, short ones too: 1/3 of the chains
             have one), a clip (1.5 to 15 s) in each gap and,
             at random, before and after; the gaps shrink to
             fit --max-chain s (one clip going on)

Clip lengths are log-uniform over their range (sparse: the total length; the segment's place in it
is uniform): short clips are the most frequent and the long ones stay a tail.

--per-silence new silence lines per silence line (default 1.5, 1 in English), then as many noise
lines and as many music lines as there are silence lines in all (real + new): the three backgrounds
in equal numbers, each at most --max-passes times the number of files of its pool (noise: ~23k
files, so ~46k lines), the five kinds other than sparse and chain sharing that count, sparse and chain one
share more each. --min-lines (2500) raises the new silence lines so that a file gets at least that
many lines and --min-fraction (0.05) of its speech lines, at most as many as its speech lines and --min-cap (100000) (corpora
with few silences), within --max-silence. --max-silence caps the silence total (real lines drawn at random; English
default 100000: Yodas2 en has 218k real ones -> 100k silence, 46k noise, 100k music).
--every-line (read speech with no _silence file, FLEURS): every line of context/<Dataset>/train.jsonl
gives one noise line and one music line, each before / after / around at random (no alone, no
between, no sparse, no chain, no silence), in clean/<Dataset>/intermediate/train_nonspeech.jsonl.
Output: clean/<Dataset>/intermediate/<name>_nonspeech.jsonl = the silence lines + the new ones,
read by clean_asr.py in place of the _silence file (base: tags stripped, "alone" lines kept with an
empty text; events/: tags kept). `custom.nonspeech.speech_seconds`, the length of speech in the line,
gives the speech_rate filter of clean_asr.py the audio the words cover. The mixed audio: 16 kHz mono flac in
converted_audios/transcript/<lang>/<Dataset>/nonspeech/. `custom.nonspeech` keeps what was mixed.
Their lengths: <name>_nonspeech_durations.tsv next to the manifest, to give clean_asr.py
--durations (no header read per line).

Translation (--task ast, --lang the source language: fr): each nemo/ast/<lang>-<tgt>/clean/<Dataset>/
intermediate/<name>_silence.jsonl (build_silence.py --task ast) with the speech of
ast/<pair>/context/<Dataset>/<name>.jsonl, the counts drawn as in ASR from its silence lines. The
lines of the ASR file nemo/asr/<lang>/clean/<Dataset>/intermediate/<name>_nonspeech.jsonl are used
first, their flac as it is: the "alone" ones, and those whose speech segments the pair has with the
same id and the same bounds (each segment text replaced by its translation, the tags where they
are; custom.nonspeech.asr_line names the ASR line), up to the count of their type and kind; the
other lines are mixed from the pair's segments into converted_audios/transcript/<pair>/<Dataset>/nonspeech/.

Mixing: the clip is one continuous background. Where there is no speech it plays at --noise-db /
--music-db from the speech RMS (alone: -35 to -20 dBFS). Under the speech the same clip, from the
same position, is added by audiomentations' AddBackgroundNoise at --bed-snr (5 to 50 dB, as ssak's
SpeechAugment). The two cross-fade over 0.3 to 1 s inside the speech; the speech segments get
20 ms fades. Every clip is checked with Silero VAD (no speech, no singing) before use.
Audible speech only: a segment is used when Silero VAD (--speech-vad 0.5) finds 0.2 s of speech or more
in it, at --min-speech-db (-40 dBFS) or more (RMS of the voiced part): cues on a pause or speech too faint
to be heard are skipped (short segments: 15-30 % of them, CFPB / ESLO; others: 2-14 %). A line of one
segment (before, after, around, sparse) gets 4 candidates and uses the first audible one; a line of
consecutive segments (between, chain) is dropped when one of them is not.
Mixed backgrounds: in --mixed-fraction (0.5) of the around / sparse / chain lines with two background
regions or more, each region draws its type (silence / noise / music, the line's type for one of them)
and its own clip: "[music] Oui. [noise]". Under a speech segment between two different backgrounds,
the bed goes from the one before to the one after (0.3-1 s crossfade at a random point).
`custom.nonspeech` then lists the regions (`regions`: type, level, clip); `type` / `background`
stay the line's type and its clip. `spans`: every region of the clip in order, [region, start, end]
(s; region: speech or its background type), for timestamps that follow the real speech.

Backgrounds (raw/): noise = sounds/Clotho (development + validation, captions with voices dropped)
and the noise/distant_noises files of -50 dBFS and over, uniformly over the files; silence = the
distant_noises files of -100 to -50 dBFS (faint room noise; levels in noise/silence/distant_noises_levels.tsv,
under -100: digital silence, not used), kept at their own level, under -50 dBFS and 15 dB or more
under the speech (as build_silence.py's gaps); music = music/fma (instrumental genres or echonest
instrumentalness > 0.8; NoDerivatives tracks and tracks of unclear licence left out) and music/JamendoMaxCaps ("instrumental" captions,
NoDerivatives tracks left out), uniformly over their files.

    python data/processing/clean_asr/build_nonspeech.py --lang fr
    python data/processing/clean_asr/build_nonspeech.py --lang en --datasets Yodas2
    python data/processing/clean_asr/build_nonspeech.py --lang fr --datasets FLEURS --every-line
    python data/processing/clean_asr/build_nonspeech.py --lang fr --datasets LVL-Atril-CTFAR --limit 40 --output-root tmp/nonspeech_test
"""
import argparse
import ast
import collections
import copy
import csv
import glob
import json
import math
import os
import random
import re
from multiprocessing import Pool

import numpy as np
import soundfile as sf

SR = 16000
DATA = os.environ["DATA_FOLDER"]
RAW, NEMO = f"{DATA}/raw", f"{DATA}/nemo"
KINDS = ["alone", "before", "after", "around", "between", "sparse", "chain"]
EXTRA_KINDS = ["sparse", "chain"]     # on top of the count of the other five
MIXABLE_KINDS = ["around", "sparse", "chain"]     # a background type per region in --mixed-fraction of them
BG_TYPES = ["silence", "noise", "music"]
TAG_SLOT = "\0bg\0"
CANDIDATES = 4       # segments offered to a line of one segment, the first audible one is used
SINGLE_KINDS = ["before", "after", "around", "sparse"]
EVERY_LINE_KINDS = ["before", "after", "around"]
VOICE_RE = re.compile(r"\b(speak\w*|talk\w*|voices?|conversation|chatter\w*|sing\w*|song|crowd|laugh\w*|shout\w*|"
                      r"yell\w*|scream\w*|cr(y|ies|ying)|murmur\w*|announc\w*|radio|television|tv|man|woman|men|women|"
                      r"people|person|child\w*|kids?|baby|boy|girl|whisper\w*|cheer\w*|chant\w*|words?)\b", re.I)
VOCAL_RE = re.compile(r"\b(vocals?|voices?|sing\w*|singer|lyric\w*|rap\w*|choir|spoken|speech|chant\w*|hum\w*)\b", re.I)
FMA_INSTRUMENTAL = {"Instrumental", "Ambient", "Classical", "Soundtrack", "Chiptune", "Drone", "Piano", "Minimalism",
                    "Post-Rock", "Ambient Electronic", "Chip Music", "Composed Music", "New Age", "Modern Jazz",
                    "Free-Jazz", "Jazz: Out", "Big Band/Swing", "Glitch", "IDM", "Techno", "House", "Downtempo"}
FMA_EXCLUDED = {"Spoken", "Poetry", "Talk Radio", "Audio Collage", "Radio", "Spoken Weird", "Comedy", "Spoken Word",
                "Hip-Hop", "Rap"}
FMA_ND_RE = re.compile(r"no ?deriv|music sharing", re.I)     # NoDerivatives (Music Sharing = BY-NC-ND)
FMA_UNCLEAR = {"CopyrightPlus", "ideology.de", "PennSound", "Orphan Work"}
TAG_RE = re.compile(r"\[[^\[\]]+\]")


# --- background pools --------------------------------------------------------------------------

def pool_clotho():
    out = []
    for split in ["development", "validation"]:
        captions = f"{RAW}/sounds/Clotho/clotho_captions_{split}.csv"
        if not os.path.exists(captions):
            continue
        with open(captions, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                path = f"{RAW}/sounds/Clotho/{split}/{row['file_name']}"
                if not any(VOICE_RE.search(row[f"caption_{i}"]) for i in range(1, 6)) and os.path.exists(path):
                    out.append(path)
    return out


def distant_noises(lo, hi):
    """distant_noises files whose RMS (whole file, noise/silence/distant_noises_levels.tsv) is in [lo, hi) dBFS."""
    with open(f"{RAW}/noise/silence/distant_noises_levels.tsv", encoding="utf-8") as f:
        return [f"{RAW}/noise/distant_noises/{r['file']}" for r in csv.DictReader(f, delimiter="\t")
                if lo <= float(r["rms_dbfs"]) < hi]


def pool_fma():
    import pandas as pd
    meta = f"{RAW}/music/fma/fma_metadata"
    tracks = pd.read_csv(f"{meta}/tracks.csv", index_col=0, header=[0, 1])
    names = pd.read_csv(f"{meta}/genres.csv", index_col=0)["title"].to_dict()
    echonest = pd.read_csv(f"{meta}/echonest.csv", index_col=0, header=[0, 1, 2])[
        ("echonest", "audio_features", "instrumentalness")].reindex(tracks.index)
    out = []
    for tid, genres, inst, lic in zip(tracks.index, tracks[("track", "genres_all")], echonest, tracks[("track", "license")]):
        if not isinstance(lic, str) or FMA_ND_RE.search(lic) or lic.strip() in FMA_UNCLEAR:
            continue
        g = {names.get(x) for x in ast.literal_eval(genres)}
        if g & FMA_EXCLUDED or not (g & FMA_INSTRUMENTAL or inst > 0.8):
            continue
        path = f"{RAW}/music/fma/fma_large_flac/{tid:06d}.flac"
        if os.path.exists(path):
            out.append(path)
    return out


def pool_jamendo():
    """Instrumental chunks of the tracks whose licence allows derivatives (licenses.tsv: id, license_ccurl
    from the per-track metadata of amaai-lab/JamendoMaxCaps; NoDerivatives and unknown ones left out)."""
    with open(f"{RAW}/music/JamendoMaxCaps/licenses.tsv", encoding="utf-8") as f:
        allowed = {r["id"] for r in csv.DictReader(f, delimiter="\t") if r["license_ccurl"] and "-nd" not in r["license_ccurl"]}
    out = []
    with open(f"{NEMO}/music/music-captioning/en/context/JamendoMaxCaps/train.jsonl", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            caption = rec["conversations"][-1]["value"]
            if "instrumental" in caption.lower() and not VOCAL_RE.search(caption.replace("instrumental", "")):
                path = next(t["value"] for t in rec["conversations"] if t.get("type") == "audio")
                if os.path.basename(path).split("_")[0] in allowed:
                    out.append(path)
    return out


def background_pools():
    """{type: [(source, files, share)]}: noise and music uniformly over their files (shares by pool size)."""
    clotho, distant = pool_clotho(), distant_noises(-50, 1)
    fma, jamendo = pool_fma(), pool_jamendo()
    n, m = len(clotho) + len(distant), len(fma) + len(jamendo)
    return {"noise": [("clotho", clotho, len(clotho) / n), ("distant_noises", distant, len(distant) / n)],
            "music": [("fma", fma, len(fma) / m), ("jamendo", jamendo, len(jamendo) / m)],
            "silence": [("distant_noises", distant_noises(-100, -50), 1.0)]}


LEVELS = {"noise": (-50, 0), "music": (-50, 0), "silence": (-100, -50)}   # dBFS of a usable clip window


# --- audio -------------------------------------------------------------------------------------

def read(path, start=0.0, duration=None):
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        f.seek(max(int(start * sr), 0))
        x = f.read(-1 if duration is None else int(duration * sr), dtype="float32", always_2d=True).mean(axis=1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype("float32")
    return x


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)


def ramp(n, k):
    """raised-cosine 0 -> 1 over the first k samples, ones after."""
    r = np.ones(n, dtype="float32")
    k = min(k, n)
    r[:k] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))
    return r


def tile(x, n):
    """x repeated (0.5 s crossfades) up to n samples."""
    if len(x) >= n:
        return x[:n]
    out = x.copy()
    while len(out) < n:
        k = min(int(0.5 * SR), len(out), len(x))
        r = ramp(k, k)
        out[-k:] = out[-k:] * r[::-1] + x[:k] * r
        out = np.concatenate([out, x[k:]])
    return out[:n]


def bed_under_speech(x, clip_file, start_sample, snr=None, rms=None):
    """The background AddBackgroundNoise (audiomentations, as ssak's SpeechAugment) adds under the
    speech x: the clip file from start_sample, at snr dB under the RMS of x, or at rms dBFS
    (silence: the clip's own level), parameters frozen."""
    from audiomentations import AddBackgroundNoise
    absolute = rms is not None
    t = AddBackgroundNoise(sounds_path=[clip_file], noise_rms="absolute" if absolute else "relative",
                           min_snr_db=snr or 0, max_snr_db=snr or 0,
                           min_absolute_rms_db=min(rms, -1) if absolute else -45, max_absolute_rms_db=min(rms, -1) if absolute else -45,
                           p=1.0, lru_cache_size=1)
    # the position in the file wraps around (a line longer than the file: the clip is tiled), and a
    # tail too short to start from goes back to 0: AddBackgroundNoise loops forever on an empty slice
    length = int(sf.info(clip_file).duration * SR)
    start_sample = start_sample % max(length, 1)
    if length - start_sample < int(0.5 * SR):
        start_sample = 0
    t.randomize_parameters(x, SR)
    t.parameters.update(snr_db=snr, rms_db=rms, noise_file_path=clip_file, noise_start_index=start_sample,
                        noise_end_index=start_sample + len(x))
    t.freeze_parameters()
    return t(samples=x, sample_rate=SR) - x


def spans_of(layout, bgs):
    """[[region, start, end], ...] of a line, s: region "speech" or the type of its background."""
    out, pos = [], 0
    for r in layout:
        n = len(r[1]) if r[0] == "speech" else r[1]
        out.append(["speech" if r[0] == "speech" else bgs[r[2]]["type"], round(pos / SR, 3), round((pos + n) / SR, 3)])
        pos += n
    return out


def mix(layout, bgs, rng, snr):
    """layout: list of ("speech", x) / ("bg", n_samples, i), in order, i: the background of the
    region in bgs. bgs: [{"clip": the VAD-checked window of info["file"] from info["offset"],
    "info", "rel": its level vs the speech (dB), "natural": silence, the clip at its own level}].
    Returns the mix, the speech level and the level of each background (dBFS)."""
    total = sum(len(r[1]) if r[0] == "speech" else r[1] for r in layout)
    speech, regions, pos = np.zeros(total, dtype="float32"), [], 0
    e = int(0.02 * SR)
    for r in layout:
        n = len(r[1]) if r[0] == "speech" else r[1]
        x = None
        if r[0] == "speech":
            x = r[1] * ramp(n, e) * ramp(n, e)[::-1]
            speech[pos:pos + n] = x
        regions.append((r[0], pos, pos + n, x, r[2] if r[0] == "bg" else None))
        pos += n
    voiced = [x for k, _, _, x, _ in regions if k == "speech"]
    speech_db = rms_db(np.concatenate(voiced)) if voiced else None
    fg_dbs = []
    for bg in bgs:
        if bg["natural"]:
            fg_dbs.append(rms_db(bg["clip"]))
            if speech_db is not None and speech_db - fg_dbs[-1] < 15:
                raise ValueError("silence clip less than 15 dB under the speech")
        else:
            fg_dbs.append(rng.uniform(-35, -20) if speech_db is None else speech_db + bg["rel"])

    # foreground: each clip at its level where there is no speech, fading out (in) inside the
    # neighbouring speech over 0.3-1 s; the AddBackgroundNoise bed fades in (out) over the same span.
    # Between two different backgrounds the bed goes from one to the other inside the speech.
    fgs = [tile(bg["clip"], total) for bg in bgs]
    fgs = [fg * 10 ** ((db - rms_db(fg)) / 20) for fg, db in zip(fgs, fg_dbs)]
    masks = np.zeros((len(bgs), total), dtype="float32")
    beds = np.zeros(total, dtype="float32")
    edge = int(0.05 * SR)

    def bed(x, i, a):
        bg = bgs[i]
        start = int(bg["info"]["offset"] * SR) + a
        return bed_under_speech(x, bg["info"]["file"], start, rms=fg_dbs[i]) if bg["natural"] else \
            bed_under_speech(x, bg["info"]["file"], start, snr)

    for j, (k, a, b, x, i) in enumerate(regions):
        if k == "bg":
            masks[i, a:b] = 1.0
            continue
        n = b - a
        prev_i = regions[j - 1][4] if j > 0 and regions[j - 1][0] == "bg" else None
        next_i = regions[j + 1][4] if j + 1 < len(regions) and regions[j + 1][0] == "bg" else None
        r_in = min(int(rng.uniform(0.3, 1.0) * SR), n // 2) if prev_i is not None else 0
        r_out = min(int(rng.uniform(0.3, 1.0) * SR), n // 2) if next_i is not None else 0
        if r_in:
            masks[prev_i, a:a + r_in] = ramp(r_in, r_in)[::-1]
        if r_out:
            masks[next_i, b - r_out:b] = np.maximum(masks[next_i, b - r_out:b], ramp(r_out, r_out))
        sides = [i for i in dict.fromkeys([prev_i, next_i]) if i is not None] or [0]
        under = bed(x, sides[0], a)
        if len(sides) == 2:
            # the switch: a 0.3-1 s crossfade centred at random between the two fades
            f = int(rng.uniform(0.3, 1.0) * SR)
            t = int(rng.uniform(r_in, max(n - r_out, r_in)))
            w = np.clip((np.arange(n) - (t - f / 2)) / max(f, 1), 0, 1).astype("float32")
            under = under * (1 - w) + bed(x, sides[1], a) * w
        under *= ramp(n, r_in or edge) * ramp(n, r_out or edge)[::-1]
        beds[a:b] = under
    fg = (np.stack(fgs) * masks).sum(axis=0)
    fg *= ramp(total, edge) * ramp(total, edge)[::-1]
    out = speech + fg + beds
    peak = np.abs(out).max()
    out = out / peak * 0.97 if peak > 0.97 else out
    return out, (None if speech_db is None else round(speech_db, 1)), [round(db, 1) for db in fg_dbs]


# --- speech ------------------------------------------------------------------------------------

def audio_turn(rec):
    return next(t for t in rec["conversations"] if t.get("type") == "audio")


def text_turn(rec):
    return next(t for t in reversed(rec["conversations"]) if t.get("from") == "Assistant")


def span(rec):
    a = audio_turn(rec)
    start = a.get("offset") or 0.0
    return a["value"], start, start + a["duration"]


def segment(rec):
    a = audio_turn(rec)
    return read(a["value"], a.get("offset") or 0.0, a["duration"])


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def short_pool(recs, min_seg, max_seg, max_words):
    """segments of min_seg to max_seg s and 1 to max_words words, for the sparse lines."""
    return [r for r in recs if min_seg <= (audio_turn(r).get("duration") or 0) <= max_seg
            and 1 <= len(TAG_RE.sub(" ", text_turn(r)["value"]).split()) <= max_words]


def chain_pool(recs, segs, shorts):
    """(windows of 3 consecutive segments of a recording, else of 2, among segs + shorts) without a
    short segment, with one."""
    short_ids = {id(r) for r in shorts}
    by_wav = collections.defaultdict(list)
    for r in {id(r): r for r in segs + shorts}.values():
        by_wav[span(r)[0]].append(r)
    plain, with_short = [], []
    for v in by_wav.values():
        v.sort(key=lambda r: span(r)[1])
        for i in range(len(v) - 1):
            w = v[i:i + 3]
            while len(w) > 1 and any(span(a)[2] > span(b)[1] + 0.01 for a, b in zip(w, w[1:])):
                w = w[:-1]
            if len(w) > 1:
                (with_short if any(id(r) in short_ids for r in w) else plain).append(w)
    return plain, with_short


def speech_pool(recs, min_seg, max_seg):
    """usable segments and (prev, next) consecutive pairs of a recording."""
    segs = [r for r in recs if min_seg <= (audio_turn(r).get("duration") or 0) <= max_seg
            and len(TAG_RE.sub(" ", text_turn(r)["value"]).split()) >= 2]
    by_wav = collections.defaultdict(list)
    for r in segs:
        by_wav[span(r)[0]].append(r)
    pairs = []
    for v in by_wav.values():
        v.sort(key=lambda r: span(r)[1])
        pairs += [(p, q) for p, q in zip(v, v[1:]) if span(p)[2] <= span(q)[1] + 0.01]
    return segs, pairs


# --- workers -----------------------------------------------------------------------------------

_w = {}


def _init(pools, vad_threshold):
    import warnings
    import torch
    from silero_vad import load_silero_vad
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    _w.update(pools=pools, threshold=vad_threshold, vad=load_silero_vad())


def audible(x, p):
    """0.2 s of speech or more for Silero VAD in the segment x, at p["min_speech_db"] dBFS or more
    (a cue on a pause, or speech too faint to be heard, is not)."""
    import torch
    from silero_vad import get_speech_timestamps
    ts = get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(x)), _w["vad"], threshold=p["speech_vad"],
                               sampling_rate=SR, min_speech_duration_ms=100)
    voiced = np.concatenate([x[t["start"]:t["end"]] for t in ts]) if ts else x[:0]
    return len(voiced) >= 0.2 * SR and rms_db(voiced) >= p["min_speech_db"]


def draw_clip(bg_type, duration, rng):
    """A clip of ~duration s (a shorter file is tiled), no speech for the VAD, not near-silent."""
    import torch
    from silero_vad import get_speech_timestamps
    sources = _w["pools"][bg_type]
    rejected = collections.Counter()
    for _ in range(50):
        source, files, _ = rng.choices(sources, weights=[s[2] for s in sources])[0]
        path = rng.choice(files)
        try:
            total = sf.info(path).duration
            start = rng.uniform(0, max(total - duration, 0))
            x = read(path, start, duration)
        except Exception:
            rejected["error"] += 1
            continue
        if len(x) < int(min(duration, 5.0) * SR):
            rejected["short"] += 1
            continue
        lo, hi = LEVELS[bg_type]
        if not lo <= rms_db(x) < hi:
            rejected["quiet" if rms_db(x) < lo else "loud"] += 1
            continue
        if get_speech_timestamps(torch.from_numpy(x), _w["vad"], threshold=_w["threshold"], sampling_rate=SR,
                                 min_speech_duration_ms=150):
            rejected["speech"] += 1
            continue
        return x, {"source": source, "file": path, "offset": round(start, 3)}, dict(rejected)
    raise RuntimeError(f"no usable {bg_type} clip in 50 draws")


def loguniform(rng, lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def make_line(job):
    key, bg_type, kind, recs, audio_dir, p = job
    rng = random.Random(key)
    tag = TAG_SLOT                  # one per background region, filled in once their types are drawn
    snr = rng.uniform(*p["bed_snr"])
    g = int(loguniform(rng, 1.5, p["max_alone"] if kind == "alone" else 5 if kind == "between" else p["max_margin"]) * SR)
    try:
        if kind in SINGLE_KINDS:    # the first audible candidate
            first = next(((r, x) for r, x in ((r, segment(r)) for r in recs) if audible(x, p)), None)
            if first is None:
                raise ValueError("no audible segment among the candidates")
            recs, first_x = [first[0]], first[1]
        texts = [text_turn(r)["value"] for r in recs]
        if kind == "alone":
            layout, text = [("bg", g)], tag
        elif kind == "before":
            layout, text = [("bg", g), ("speech", first_x)], f"{tag} {texts[0]}"
        elif kind == "after":
            layout, text = [("speech", first_x), ("bg", g)], f"{texts[0]} {tag}"
        elif kind == "around":
            g2 = int(loguniform(rng, 1.5, p["max_margin"]) * SR)
            layout, text = [("bg", g), ("speech", first_x), ("bg", g2)], f"{tag} {texts[0]} {tag}"
        elif kind == "chain":
            k = rng.choice([2, 3]) if len(recs) == 3 else 2
            speech = [segment(r) for r in recs[:k]]
            if not all(audible(x, p) for x in speech):
                raise ValueError("chain segment not audible")
            edges = [rng.random() < 0.5, rng.random() < 0.5]          # a clip before, after
            gaps = [loguniform(rng, 1.5, p["max_margin"]) for _ in range(k - 1 + sum(edges))]
            room = p["max_chain"] - sum(len(x) for x in speech) / SR
            if room < 1.5 * len(gaps):
                raise ValueError("chain longer than --max-chain")
            if sum(gaps) > room:            # shrink the gaps above 1.5 s to fit
                over = (sum(gaps) - room) / sum(g_ - 1.5 for g_ in gaps)
                gaps = [g_ - (g_ - 1.5) * over for g_ in gaps]
            gaps = iter(int(g_ * SR) for g_ in gaps)
            layout, words = ([("bg", next(gaps))], [tag]) if edges[0] else ([], [])
            for j, x in enumerate(speech):
                if j:
                    layout.append(("bg", next(gaps)))
                    words.append(tag)
                layout.append(("speech", x))
                words.append(texts[j])
            if edges[1]:
                layout.append(("bg", next(gaps)))
                words.append(tag)
            text = " ".join(words)
        elif kind == "sparse":
            total_bg = loguniform(rng, *p["sparse_length"])
            g = int(rng.uniform(1.5, total_bg - 1.5) * SR)
            layout = [("bg", g), ("speech", first_x), ("bg", int(total_bg * SR) - g)]
            text = f"{tag} {texts[0]} {tag}"
        else:
            speech = [segment(r) for r in recs]
            if not all(audible(x, p) for x in speech):
                raise ValueError("between segment not audible")
            layout = [("speech", speech[0]), ("bg", g), ("speech", speech[1])]
            text = f"{texts[0]} {tag} {texts[1]}"
        total = sum(len(x) if k == "speech" else x for k, x in layout)
        n_bg = sum(k == "bg" for k, _ in layout)
        mixed = kind in MIXABLE_KINDS and n_bg > 1 and rng.random() < p["mixed_fraction"]
        if mixed:       # a type drawn per region, bg_type for one of them (the counts per type hold)
            types = [rng.choice(BG_TYPES) for _ in range(n_bg)]
            main = rng.randrange(n_bg)
            types[main] = bg_type
        else:
            types, main = [bg_type], 0
        bgs, rejected = [], collections.Counter()
        for t in types:
            clip, info, rej = draw_clip(t, total / SR, rng)
            rejected.update(rej)
            bgs.append({"type": t, "clip": clip, "info": info, "natural": t == "silence",
                        "rel": rng.uniform(*p["music_db" if t == "music" else "noise_db"])})   # unused for silence
        regions = iter(range(n_bg)) if mixed else iter([0] * n_bg)
        layout = [(k, x, next(regions)) if k == "bg" else (k, x) for k, x in layout]
        for r in layout:
            if r[0] == "bg":
                text = text.replace(TAG_SLOT, f"[{bgs[r[2]]['type']}]", 1)
        x, speech_db, fg_dbs = mix(layout, bgs, rng, snr)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    out = copy.deepcopy(recs[0])
    out["id"] = f"{recs[0]['id']}_{bg_type}{kind}{key.rsplit(':', 1)[1]}"
    path = f"{audio_dir}/{out['id']}.flac"
    sf.write(path, x, SR, format="FLAC")
    a = audio_turn(out)
    a["value"], a["duration"] = path, round(len(x) / SR, 3)
    a.pop("offset", None)
    text_turn(out)["value"] = text
    out.setdefault("custom", {})["nonspeech"] = {
        "kind": kind, "type": bg_type, "speech_ids": [] if kind == "alone" else [r["id"] for r in recs],
        "speech_seconds": round(sum(len(r[1]) for r in layout if r[0] == "speech") / SR, 3),
        "fg_db": fg_dbs[main], "speech_db": speech_db, "rel_db": None if kind == "alone" else round(bgs[main]["rel"], 1),
        "bed_snr": None if kind == "alone" or bg_type == "silence" else round(snr, 1), "background": bgs[main]["info"],
        "rejected_clips": dict(rejected), "spans": spans_of(layout, bgs)}
    if mixed:
        out["custom"]["nonspeech"]["regions"] = [
            {"type": bg["type"], "fg_db": db, "rel_db": None if bg["natural"] else round(bg["rel"], 1), "background": bg["info"]}
            for bg, db in zip(bgs, fg_dbs)]
    return out, None


# --- main --------------------------------------------------------------------------------------

def ast_inputs(lang, datasets):
    """(dataset, silence file, speech input) for the _silence files of nemo/ast/<lang>-*/clean/."""
    out = []
    for sil in sorted(glob.glob(f"{NEMO}/ast/{lang}-*/clean/*/intermediate/*_silence.jsonl")):
        pair, ds = sil.split("/")[-5], sil.split("/")[-3]
        if datasets and ds not in datasets:
            continue
        src = f"{NEMO}/ast/{pair}/context/{ds}/" + os.path.basename(sil)[: -len("_silence.jsonl")] + ".jsonl"
        if not os.path.exists(src):
            raise SystemExit(f"[{pair}/{ds}] no speech input for {sil}")
        out.append((f"{pair}/{ds}", sil, src))
    return out


def bounds(rec):
    _, start, end = span(rec)
    return round(start, 2), round(end, 2)


def retext(text, ids, asr, ast_):
    """The text of an ASR nonspeech line with each segment text replaced by its translation, and the
    ids of the segments it holds (a chain may use the first ones of speech_ids); None when a segment
    text is not found in order or something else than background tags is left between them."""
    out, pos, used = [], 0, []
    for i in ids:
        j = text.find(asr[i], pos)
        if j < 0:
            break
        if TAG_RE.sub("", text[pos:j]).strip():
            return None
        out += [text[pos:j], ast_[i]]
        pos = j + len(asr[i])
        used.append(i)
    if not used or TAG_RE.sub("", text[pos:]).strip():
        return None
    return "".join(out) + text[pos:], used


def reusable(asr_file, asr_src, ast_recs, rng):
    """{(type, kind): [lines]} of the ASR nonspeech file for a translation pair (module docstring), in a
    random order, and the count of ASR lines whose segments the pair does not have."""
    asr = {r["id"]: r for r in load(asr_src)}
    ast_by_id = {r["id"]: r for r in ast_recs}
    out, missed = collections.defaultdict(list), 0
    for line in load(asr_file):
        ns = (line.get("custom") or {}).get("nonspeech")
        if not ns:
            continue                    # a real silence line: the pair has its own
        ids = ns["speech_ids"]
        if ids and not all(i in asr and i in ast_by_id and bounds(asr[i]) == bounds(ast_by_id[i]) for i in ids):
            missed += 1
            continue
        base = ast_by_id[ids[0]] if ids else rng.choice(ast_recs)
        text, used = text_turn(line)["value"], []
        if ids:
            r = retext(text, ids, {i: text_turn(asr[i])["value"] for i in ids},
                       {i: text_turn(ast_by_id[i])["value"] for i in ids})
            if r is None:
                missed += 1
                continue
            text, used = r
        new = copy.deepcopy(base)
        new["id"] = line["id"]
        a, a_line = audio_turn(new), audio_turn(line)
        a["value"], a["duration"] = a_line["value"], a_line["duration"]
        a.pop("offset", None)
        text_turn(new)["value"] = text
        new.setdefault("custom", {})["nonspeech"] = {**ns, "speech_ids": used, "asr_line": line["id"]}
        out[(ns["type"], ns["kind"])].append(new)
    for v in out.values():
        rng.shuffle(v)
    return out, missed


def inputs(lang, datasets, every_line=False):
    """(dataset, silence file, speech input) for the _silence files of nemo/asr/<lang>/clean/;
    every_line: (dataset, None, context/<dataset>/train.jsonl)."""
    if every_line:
        out = [(ds, None, f"{NEMO}/asr/{lang}/context/{ds}/train.jsonl") for ds in datasets or []]
        for ds, _, src in out:
            if not os.path.exists(src):
                raise SystemExit(f"[{ds}] no {src}")
        return out
    out = []
    for sil in sorted(glob.glob(f"{NEMO}/asr/{lang}/clean/*/intermediate/*_silence.jsonl")):
        ds = sil.split("/")[-3]
        if datasets and ds not in datasets:
            continue
        name = os.path.basename(sil)[: -len("_silence.jsonl")] + ".jsonl"
        src = os.path.join(os.path.dirname(sil), name)
        if not os.path.exists(src):
            src = f"{NEMO}/asr/{lang}/context/{ds}/{name}"
        if not os.path.exists(src):
            raise SystemExit(f"[{ds}] no speech input for {sil}")
        out.append((ds, sil, src))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["asr", "ast"], default="asr")
    p.add_argument("--lang", required=True, help="ast: the source language, every <lang>-<tgt> pair")
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--per-silence", type=float, help="default: 1.5, 1 in English;"
                   " new silence lines per silence line, then noise = music = all the silence lines")
    p.add_argument("--max-silence", type=int, default=0,
                   help="at most that many silence lines (real + new) per file, the real ones drawn at random "
                        "(English: 100000); noise and music follow the silence total, within their caps")
    p.add_argument("--every-line", action="store_true",
                   help="one noise + one music line per line of context/<Dataset>/train.jsonl (FLEURS), needs --datasets")
    p.add_argument("--min-lines", type=int, default=2500,
                   help="at least that many lines per file and --min-fraction of its speech lines, at most its speech lines: new silence "
                        "lines added until silence, noise and music (each the silence total) reach it")
    p.add_argument("--min-fraction", type=float, default=0.05, help="see --min-lines")
    p.add_argument("--min-cap", type=int, default=100000, help="--min-lines / --min-fraction ask at most that many lines")
    p.add_argument("--max-passes", type=float, default=2.0, help="at most that many lines per file of the pool, per file")
    p.add_argument("--limit", type=int, default=0, help="at most N new lines per file (a test)")
    p.add_argument("--output-root", help="write under this directory instead of $DATA_FOLDER (a test)")
    p.add_argument("--min-seg", type=float, default=1.5)
    p.add_argument("--max-seg", type=float, default=12.0)
    p.add_argument("--max-margin", type=float, default=15.0, help="clip before / after the speech (before, after, around), s")
    p.add_argument("--max-alone", type=float, default=40.0, help="alone clip, s")
    p.add_argument("--sparse-seg", type=float, nargs=2, default=[0.3, 2.0], help="sparse: speech segment length range, s")
    p.add_argument("--sparse-words", type=int, default=3, help="sparse: at most that many words")
    p.add_argument("--mixed-fraction", type=float, default=0.5,
                   help="around / sparse / chain lines with 2 background regions or more: that share draws a type per region")
    p.add_argument("--max-chain", type=float, default=45.0, help="chain: at most that long, s")
    p.add_argument("--sparse-length", type=float, nargs=2, default=[10.0, 40.0], help="sparse: clip length range around the speech, s")
    p.add_argument("--music-db", type=float, nargs=2, default=[-12.0, 0.0], help="music RMS vs speech RMS, dB range")
    p.add_argument("--noise-db", type=float, nargs=2, default=[-15.0, -3.0])
    p.add_argument("--bed-snr", type=float, nargs=2, default=[5.0, 50.0],
                   help="speech RMS over the background under it, dB range (ssak SpeechAugment)")
    p.add_argument("--vad-threshold", type=float, default=0.3, help="VAD threshold of the clip check (no speech in a clip)")
    p.add_argument("--speech-vad", type=float, default=0.5, help="VAD threshold of the audible-speech check of a segment")
    p.add_argument("--min-speech-db", type=float, default=-40.0, help="audible: RMS of the voiced part of a segment, dBFS")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    per_silence = args.per_silence if args.per_silence is not None else (1.0 if args.lang == "en" else 1.5)
    if args.max_silence == 0 and args.lang == "en":
        args.max_silence = 100000
    root = os.path.abspath(args.output_root) if args.output_root else DATA
    params = {"music_db": args.music_db, "noise_db": args.noise_db, "bed_snr": args.bed_snr,
              "max_margin": args.max_margin, "max_alone": args.max_alone, "sparse_length": args.sparse_length,
              "max_chain": args.max_chain, "mixed_fraction": args.mixed_fraction,
              "speech_vad": args.speech_vad, "min_speech_db": args.min_speech_db}

    files = ast_inputs(args.lang, args.datasets) if args.task == "ast" else \
        inputs(args.lang, args.datasets, args.every_line)
    if not files:
        raise SystemExit("no _silence input")
    pools = background_pools()
    print("backgrounds:", {t: {s: len(f) for s, f, _ in v} for t, v in pools.items()}, flush=True)
    caps = {t: int(args.max_passes * sum(len(f) for _, f, _ in v)) for t, v in pools.items()}

    with Pool(args.workers, initializer=_init, initargs=(pools, args.vad_threshold)) as pool:
        for ds, sil, src in files:
            if args.every_line:
                sil = os.path.join(os.path.dirname(src).replace("/context/", "/clean/"), "intermediate",
                                   os.path.basename(src)[: -len(".jsonl")] + "_silence.jsonl")   # for the names only
                silence, shorts, recs = [], [], []
                segs, pairs = speech_pool(load(src), 0.5, 1e9)
            else:
                silence = load(sil)
                recs = load(src)
                segs, pairs = speech_pool(recs, args.min_seg, args.max_seg)
                shorts = short_pool(recs, *args.sparse_seg, args.sparse_words)
            chains, chains_short = chain_pool(recs, segs, shorts) if not args.every_line else ([], [])
            local = [r for r in segs[:50] if os.path.exists(span(r)[0])]
            if not local:
                print(f"[{ds}] {os.path.basename(src)}: audio not reachable here, skipped", flush=True)
                continue
            rng = random.Random(f"{args.seed}:{args.lang}:{ds}:{os.path.basename(sil)}")
            order, pair_order = rng.sample(segs, len(segs)), rng.sample(pairs, len(pairs))
            short_order = rng.sample(shorts, len(shorts))
            chain_order = {"plain": rng.sample(chains, len(chains)), "short": rng.sample(chains_short, len(chains_short))}
            used = collections.Counter()

            def take(kind):
                if kind == "between" and pair_order:
                    i = used["pair"]
                    used["pair"] += 1
                    return list(pair_order[i % len(pair_order)])
                if kind == "chain":
                    pick = "short" if chain_order["short"] and (not chain_order["plain"] or rng.random() < 1 / 3) else "plain"
                    used["chain_" + pick] += 1
                    return list(chain_order[pick][(used["chain_" + pick] - 1) % len(chain_order[pick])])
                if kind == "sparse":
                    used["short"] += CANDIDATES
                    return [short_order[(used["short"] - CANDIDATES + j) % len(short_order)] for j in range(CANDIDATES)]
                n = 2 if kind == "between" else CANDIDATES
                out = [order[(used["seg"] + j) % len(order)] for j in range(n)]
                used["seg"] += n
                return out

            if args.task == "ast":
                pair, name = ds.split("/")[0], os.path.basename(src)
                audio_dir = f"{root}/converted_audios/transcript/{pair}/{ds.split('/')[1]}/nonspeech"
                asr_dir = f"{NEMO}/asr/{args.lang}/clean/{ds.split('/')[1]}/intermediate"
                asr_file = f"{asr_dir}/{name[: -len('.jsonl')]}_nonspeech.jsonl"
                asr_src = f"{asr_dir}/{name}"
                if not os.path.exists(asr_src):
                    asr_src = f"{NEMO}/asr/{args.lang}/context/{ds.split('/')[1]}/{name}"
                reuse, missed = reusable(asr_file, asr_src, recs, random.Random(f"{args.seed}:{sil}:reuse")) \
                    if os.path.exists(asr_file) else ({}, 0)
            else:
                rel = os.path.relpath(os.path.dirname(os.path.dirname(sil)), f"{NEMO}/asr/{args.lang}/clean")
                audio_dir = f"{root}/converted_audios/transcript/{args.lang}/{rel}/nonspeech"
                reuse, missed = {}, 0
            reused = []
            os.makedirs(audio_dir, exist_ok=True)
            jobs = []
            if args.every_line:
                for bg_type in ["noise", "music"]:
                    for i, r in enumerate(segs[: args.limit or None]):
                        key = f"{args.seed}:{src}:{bg_type}:{i}"
                        jobs.append((key, bg_type, random.Random(key + ":kind").choice(EVERY_LINE_KINDS), [r], audio_dir, params))
            n_silence = min(round(per_silence * len(silence)), caps["silence"])
            if args.limit:
                n_silence = min(n_silence, args.limit)
            if not args.every_line:
                floor = min(len(recs), max(args.min_lines, int(args.min_fraction * len(recs))), args.min_cap)
                n_silence = max(n_silence, min(-(-floor // 3) - len(silence), caps["silence"]))
            if args.max_silence and len(silence) + n_silence > args.max_silence:
                # real silence lines drawn at random so that real + new = max_silence (new ones kept: varied room noise)
                n_silence = min(n_silence, args.max_silence)
                kept = args.max_silence - n_silence
                print(f"[{ds}] {os.path.basename(sil)}: {kept} of the {len(silence)} silence lines kept (--max-silence)", flush=True)
                silence = random.Random(f"{args.seed}:{sil}:max_silence").sample(silence, kept)
            missing = {"sparse": not short_order, "chain": not (chains or chains_short)}
            kinds = [k for k in KINDS if not missing.get(k)]
            for bg_type in [] if args.every_line else ["silence", "noise", "music"]:
                n = n_silence if bg_type == "silence" else min(len(silence) + n_silence, caps[bg_type])
                n += n // 5 * sum(k in kinds for k in EXTRA_KINDS)     # one share each on top of the other five kinds
                if args.limit:
                    n = min(n, args.limit)
                left = collections.Counter(kinds[i % len(kinds)] for i in range(n))
                for kind in kinds:
                    got = reuse.get((bg_type, kind), [])[: left[kind]]
                    reused += got
                    left[kind] -= len(got)
                i = 0
                for kind in kinds:
                    for _ in range(left[kind]):
                        jobs.append((f"{args.seed}:{sil}:{bg_type}:{i}", bg_type, kind, take(kind), audio_dir, params))
                        i += 1
            lines, errors = list(reused), collections.Counter()
            for line, err in pool.imap_unordered(make_line, jobs, chunksize=4):
                if line is None:
                    errors[err] += 1
                else:
                    lines.append(line)
            out = sil[: -len("_silence.jsonl")] + "_nonspeech.jsonl"
            if args.output_root:
                out = os.path.join(root, os.path.relpath(out, DATA))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out + ".tmp", "w", encoding="utf-8") as f:
                for line in sorted(silence + lines, key=lambda r: r["id"]):
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
            os.replace(out + ".tmp", out)
            # the length of every mixed file, for the `durations` of the audio_bounds filter of clean_asr.py
            # (else it reads each header over NFS)
            with open(out[: -len(".jsonl")] + "_durations.tsv", "w", encoding="utf-8") as f:
                for line in lines:
                    a = audio_turn(line)
                    f.write(f"{a['value']}\t{a['duration']}\n")
            kinds = collections.Counter((l["custom"]["nonspeech"]["type"], l["custom"]["nonspeech"]["kind"]) for l in lines)
            n_mixed = sum("regions" in l["custom"]["nonspeech"] for l in lines)
            srcs = collections.Counter(l["custom"]["nonspeech"]["background"]["source"] for l in lines)
            rej = collections.Counter()
            for l in lines:
                rej.update(l["custom"]["nonspeech"]["rejected_clips"])
            hours = sum(audio_turn(l)["duration"] for l in lines) / 3600
            if args.task == "ast":
                print(f"[{ds}] {len(reused)} ASR lines reused ({missed} whose segments the pair has not)", flush=True)
            print(f"[{ds}] {os.path.basename(sil)}: {len(silence)} silence + {len(lines)} new lines ({hours:.1f} h, "
                  f"{len(segs)} segments, {len(pairs)} pairs, {len(shorts)} short segments, segments used {used['seg']}, "
                  f"pairs used {used['pair']}, short segments used {used['short']}, chains {len(chains)} + {len(chains_short)} "
                  f"with a short segment, used {used['chain_plain']} + {used['chain_short']}) "
                  f"-> {out}\n    {n_mixed} with mixed backgrounds {dict(sorted(kinds.items()))} {dict(srcs)} clips rejected {dict(rej)} "
                  f"errors {sum(errors.values())} {errors.most_common(3)}", flush=True)


if __name__ == "__main__":
    main()
