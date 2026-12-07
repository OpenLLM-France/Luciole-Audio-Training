"""formatted/<Dataset>/full/ of the diarization data, for data/contexts/kv_render.py ,
as build_formatted.py does for ASR.

    nemo/diarization/<lang>/<ds>/clean/timestamps_asr/<split>.jsonl -> nemo/diarization/<lang>/formatted/<ds>/
      source/  the inputs, copied
      full/    <split>_digits.jsonl (a conversation per line), <split>_rejected.jsonl, <split>_stats.json

The Assistant text of a full line has a turn per line with all it can say, "<S1> [0.00] <fr> text [1.20]"
(times in s from the start of the audio turn), every turn with its language tag; the renderer
(kv_render.py) writes it with or without the speakers, timestamps, words, language tags, case or
punctuation.

AMI, ICSI: cased and punctuated (custom.case cased_punct). CFPP2000, ESLO, TCOF are transcribed
without sentence case nor punctuation: their turns take the case and punctuation of the recased ASR
text (nemo/asr/fr/context/<corpus>/*_recasepunc.jsonl, the linto-punctuation model's output),
aligned over the conversation (trs_asr.transfer_format, as the ASR lines got them), then the
clean_asr.py `recased` and `finish` filters of conf/fr.yaml. A conversation with a turn that does not
align, or that a filter drops, keeps its transcription and is rendered in lowercase without punctuation
only (custom.case lower_nopunct).

CVCodeSwitching*_diarization: built by build_formatted_codeswitching.py (the same full/ text as the
ASR version, numbers converted clip by clip).

No numbers rule (the renderer states <digits> when the output has some, else <no_digits>), no events
(none in these sources); the hesitations are kept (the transcription's: custom.verbatim, <disfluencies>).

    python data/processing/clean_asr/build_formatted_diarization.py [--datasets fr/cfpp2000 ...]
"""
import argparse
import collections
import difflib
import glob
import json
import os
import random
import re
import shutil
import sys
from collections import Counter

import clean_asr as C

sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "datasets2nemo", "fr"))
from trs_asr import TAG_RE as TRS_TAG_RE, _words, norm_word, transfer_format  # noqa: E402

ROOT = os.path.join(os.environ["DATA_FOLDER"], "nemo")
DIAR = ["en/ami", "en/icsi", "fr/cfpp2000", "fr/eslo", "fr/tcof"]
RECASED = {"cfpp2000": ["CFPP2000"], "eslo": ["ESLO"], "tcof": ["TCOF_Adultes", "TCOF_Enfants"]}
TURN_RE = re.compile(r"^(<S\d+>) \[(\d+\.\d+)\] (?:<([a-z]{2,3})> )?(.*?) ?\[(\d+\.\d+)\]$")


def audio_turn(rec):
    return next(t for t in rec["conversations"] if t.get("type") == "audio")


def tagged(lang, text):
    """'<fr> a b' (nothing for a turn with no words: its times only)."""
    text = " ".join(text.split())
    return f"<{lang}> {text}" if text else ""


def turn_line(speaker, start, end, pieces):
    """'<S1> [0.00] <fr> a b [1.20]' of the tagged words of a turn."""
    return f"{speaker} [{start:.2f}] " + (f"{pieces} " if pieces else "") + f"[{end:.2f}]"


class Recased:
    """The recased ASR lines of a French corpus, by audio file, and the clean_asr.py filters that
    finish them."""

    def __init__(self, corpus):
        self.lines = collections.defaultdict(list)
        for d in RECASED[corpus]:
            for f in sorted(glob.glob(f"{ROOT}/asr/fr/context/{d}/*_recasepunc.jsonl")):
                for line in open(f, encoding="utf-8"):
                    r = json.loads(line)
                    a = audio_turn(r)
                    s = a.get("offset", 0.0)
                    self.lines[a["value"]].append((s, s + a["duration"], r["conversations"][-1]["value"]))
        for v in self.lines.values():
            v.sort()
        cfg = C.load_config(os.path.join(C.REPO_ROOT, "data", "processing", "clean_asr", "conf", "fr.yaml"))
        specs = list(C.resolve_filters(["recased", "finish"], cfg.get("blocks") or {}))
        self.filters = C.build_filters(specs, {"dataset": corpus, "inputs": [], "root": ROOT, "tag_tables": {},
                                               "tags": [], "extra_lengths": {}})

    def transfer(self, audio, start, end, texts):
        """The turn texts with the case and punctuation of the recased lines of [start, end] of the
        audio, finished by the filters; None when a turn does not align or a filter drops it."""
        formatted = " ".join(t for s, e, t in self.lines.get(audio, []) if s < end - 0.01 and e > start + 0.01)
        if not formatted:
            return None
        ftoks = formatted.split()
        fw, fmap = [], []
        for k, tok in enumerate(ftoks):
            pieces = _words(tok)[0]
            fw += pieces
            fmap += [k] * len(pieces)
        fkey = [norm_word(t) if not TRS_TAG_RE.match(t) else None for t in fw]
        rkey, rturn = [], []
        for i, t in enumerate(texts):
            for tok in t.split():
                if TRS_TAG_RE.match(tok) or tok in {"?", "!", "."}:
                    continue
                for p in re.split(r"(?<=\w)-(?=\w)", tok):
                    rkey.append(norm_word(p))
                    rturn.append(i)
        span = {}
        for a, b, size in difflib.SequenceMatcher(None, rkey, fkey, autojunk=False).get_matching_blocks():
            for k in range(size):
                i, f = rturn[a + k], fmap[b + k]
                lo, hi = span.get(i, (f, f))
                span[i] = (min(lo, f), max(hi, f))
        out = []
        for i, t in enumerate(texts):
            if i not in span:
                return None
            text, ratio = transfer_format(t, " ".join(ftoks[span[i][0]:span[i][1] + 1]))
            if ratio < 0.8:
                return None
            s = C.Sample({"id": "", "conversations": [{"from": "Assistant", "value": text, "type": "text"}]},
                         random.Random(0))
            for f in self.filters:
                if not f(s):
                    return None
            out.append(s.text)
        return out


def diar_lines(path, lang, recased, stats):
    """(record, full text, case) of each conversation of a clean/timestamps_asr manifest."""
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        stats["lines"] += 1
        turns = [TURN_RE.match(t) for t in rec["conversations"][-1]["value"].split("\n")]
        if not turns or any(m is None for m in turns):
            yield rec, None, "turn format"
            continue
        texts = [m[4] for m in turns]
        case = "cased_punct"
        if recased is not None:
            a = audio_turn(rec)
            off = a.get("offset", 0.0)
            new = recased.transfer(a["value"], off, off + a["duration"], texts)
            case = "cased_punct" if new is not None else "lower_nopunct"
            stats[f"case {case}"] += 1
            texts = new or texts
        out = [turn_line(m[1], float(m[2]), float(m[5]), tagged(lang, text)) for m, text in zip(turns, texts)]
        yield rec, "\n".join(out), case


def write(name, base, items, out_dir, custom_of, stats):
    full = os.path.join(out_dir, "full", base)
    with open(full + "_digits.jsonl.tmp", "w", encoding="utf-8") as fout, \
            open(full + "_rejected.jsonl.tmp", "w", encoding="utf-8") as frej:
        for rec, text, case in items:
            if text is None:
                stats["rejected " + case] += 1
                frej.write(json.dumps({**rec, "custom": {"dataset_name": name, "rejected": case}}, ensure_ascii=False) + "\n")
                continue
            out = {"id": rec["id"], "conversations": [audio_turn(rec), {"from": "Assistant", "value": text, "type": "text"}],
                   "custom": {**custom_of(rec), "case": case}}
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            stats["kept"] += 1
    for suffix in ("_digits.jsonl", "_rejected.jsonl"):
        os.replace(full + suffix + ".tmp", full + suffix)
    json.dump(dict(stats), open(full + "_stats.json", "w"), indent=1)
    print(f"{name}/{base}: {dict(stats)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=DIAR)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    for name in args.datasets:
        lang, ds = name.split("/")
        out_dir = f"{ROOT}/diarization/{lang}/formatted/{ds}"
        inputs = sorted(glob.glob(f"{ROOT}/diarization/{lang}/{ds}/clean/timestamps_asr/*.jsonl"))
        os.makedirs(os.path.join(out_dir, "source"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "full"), exist_ok=True)
        recased = None
        for path in inputs:
            base = os.path.splitext(os.path.basename(path))[0]
            if os.path.exists(os.path.join(out_dir, "full", base + "_digits.jsonl")) and not args.overwrite:
                print(f"skip {path}: in {out_dir}/full (use --overwrite)")
                continue
            src = os.path.join(out_dir, "source", os.path.basename(path))
            shutil.copyfile(path, src)
            stats = Counter()
            if lang == "fr" and recased is None:
                recased = Recased(ds)

            def custom_of(rec, lang=lang, ds=ds):
                return {"dataset_name": f"{ds}_diarization", "language": lang, "diarization": True,
                        "inline_tags": True, "events": False, "hesitations": False, "verbatim": True,
                        "numbers": "none"}
            items = diar_lines(src, lang, recased, stats)
            write(name, base, items, out_dir, custom_of, stats)


if __name__ == "__main__":
    main()
