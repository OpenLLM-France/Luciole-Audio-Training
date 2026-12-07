"""Glue speech clips into one audio, with a common background: the audio of the synthetic
concatenations (generate_cv_codeswitching.py, build_formatted_speaker.py).

    prepare(audio)   a clip cut to its speech found by Silero VAD (MARGIN_START / MARGIN_END kept:
                     the leading / trailing silence goes, and so do the clicks of a recorder, short
                     but loud), at TARGET_RMS_DB (RMS of the speech frames, peak capped to PEAK_DB),
                     with FADE fades; None when the VAD finds no speech or the speech is not
                     audible (VAD AUDIBLE_VAD, AUDIBLE_MIN_S voiced at AUDIBLE_MIN_DB dBFS or more:
                     a text on audio that sounds empty teaches hallucination)
    join(parts, rng, snr, seed)
                     the prepared clips separated by PAUSE s of very low noise (NOISE_DB) and,
                     when snr is not None, one noise clip under the whole audio, pauses included
                     (it ties the clips together, whose own background noise differs), at snr dB
                     under the speech RMS: the noise pools and clip draw of build_nonspeech.py
                     (Clotho without voices + distant_noises, checked with Silero VAD); returns
                     the audio, the (start, end) s of each clip and the background's description

The workers of a Pool start with init_worker(noise_pools()) (noise_pools() in the parent: the
pools when backgrounds are drawn, else None: the VAD only).

    import audio_concat as AC
"""
import os
import random
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "processing", "clean_asr"))

SR = 16000
VAD_THRESHOLD = 0.5
MARGIN_START, MARGIN_END, FRAME = 0.05, 0.1, 0.02   # kept before / after the speech found by the VAD
TARGET_RMS_DB, PEAK_DB, NOISE_DB = -22.0, -1.0, -70.0
PAUSE = (0.15, 0.8)
FADE = 0.02
BACKGROUND_VAD_THRESHOLD = 0.3     # a noise clip with speech in it is not used (build_nonspeech.py default)
SNR = (5.0, 50.0)                  # the background SNR range (dB under the speech), as build_nonspeech.py
AUDIBLE_VAD, AUDIBLE_MIN_S, AUDIBLE_MIN_DB = 0.5, 0.2, -40.0   # build_nonspeech.py audible()

_vad = {}


def db(x):
    return 10 ** (x / 20)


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


def read(path):
    """A clip as mono float32 at SR (another rate is an error)."""
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz")
    return audio


def speech_timestamps(audio, threshold):
    import torch
    from silero_vad import get_speech_timestamps
    if "model" not in _vad:
        init_worker()
    return get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(audio)), _vad["model"], threshold=threshold,
                                 sampling_rate=SR, min_speech_duration_ms=100, speech_pad_ms=0)


def audible(audio, speech=None):
    """AUDIBLE_MIN_S of speech or more for the VAD (at AUDIBLE_VAD), at AUDIBLE_MIN_DB dBFS or more."""
    speech = speech_timestamps(audio, AUDIBLE_VAD) if speech is None else speech
    voiced = np.concatenate([audio[t["start"]:t["end"]] for t in speech]) if speech else audio[:0]
    return len(voiced) >= AUDIBLE_MIN_S * SR and \
        20 * np.log10(np.sqrt(np.mean(voiced ** 2)) + 1e-12) >= AUDIBLE_MIN_DB


def prepare(audio, check_audible=True):
    """The speech of the clip at TARGET_RMS_DB with fades, None when there is none to hear."""
    speech = speech_timestamps(audio, VAD_THRESHOLD)
    if not speech or (check_audible and not audible(audio, speech if AUDIBLE_VAD == VAD_THRESHOLD else None)):
        return None
    start = max(0, speech[0]["start"] - int(MARGIN_START * SR))
    end = min(len(audio), speech[-1]["end"] + int(MARGIN_END * SR))
    audio = audio[start:end].astype(np.float32)
    frame = int(FRAME * SR)
    n = len(audio) // frame
    energy = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12) if n else np.array([1e-6])
    level = 20 * np.log10(energy)
    speech_frames = energy[level > level.max() - 30]   # the RMS of the speech frames, not of the pauses
    audio = audio * (db(TARGET_RMS_DB) / max(np.sqrt(np.mean(speech_frames ** 2)), 1e-6))
    peak = np.abs(audio).max()
    if peak > db(PEAK_DB):
        audio = audio * (db(PEAK_DB) / peak)
    fade = min(int(FADE * SR), len(audio) // 2)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        audio[:fade] *= ramp
        audio[-fade:] *= ramp[::-1]
    return audio


def pause_length(rng):
    """The length in samples of a pause between two clips (rng: a numpy Generator)."""
    return int(rng.uniform(*PAUSE) * SR)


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


def join(parts, rng, snr=None, seed=0, pauses=None):
    """(audio, [(start, end) s of each part], background or None): the prepared parts separated by
    low-noise pauses (`pauses`: their lengths in samples, else drawn with rng, a numpy Generator),
    a background at `snr` dB under the speech when snr is not None (`seed`: its draw)."""
    pieces, bounds, t = [], [], 0
    for k, part in enumerate(parts):
        if k:
            n = pauses[k - 1] if pauses is not None else pause_length(rng)
            pieces.append(rng.normal(0, db(NOISE_DB), n).astype(np.float32))
            t += n
        pieces.append(part)
        bounds.append((round(t / SR, 3), round((t + len(part)) / SR, 3)))
        t += len(part)
    out = np.concatenate(pieces)
    background = None
    if snr is not None:
        speech = np.concatenate(parts)
        out, background = add_background(out, np.sqrt(np.mean(speech ** 2)), snr, seed)
    return out, bounds, background


def write(path, audio, fmt="flac"):
    """The audio as 16-bit `fmt`, written atomically."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path + ".tmp", audio, SR, format=fmt.upper(), subtype="PCM_16")
    os.replace(path + ".tmp", path)
