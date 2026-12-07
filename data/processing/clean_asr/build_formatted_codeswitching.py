"""formatted/<Dataset>/full/ of the code-switching datasets (nemo/misc/codeswitching/), for
data/contexts/kv_render.py, as build_formatted.py does for the datasets of the clean_asr.py configs.

    nemo/misc/codeswitching/<Dataset>/<name>.jsonl -> nemo/misc/codeswitching/formatted/<Dataset>/source/<name>.jsonl
                                                      .../full/<name>_{digits,words,rejected}.jsonl, <name>_stats.json

Their text is already clean (CVCodeSwitching*: clean/ CommonVoice clips and clean/ AST
translations; CS-FLEURS: as imported), so no filter runs. The Assistant text of a full line carries
a language tag at each language change (`custom.inline_tags`), that the renderer keeps or removes:
  CVCodeSwitching     a turn per clip, "<S1> [0.00] <fr> text [2.74]" (speakers in order of
                      appearance, the clip's times in the audio, the transcript after its language tag)
  CVCodeSwitchingAST  the same with the translation of each clip into the target (`custom.target`),
                      after the tag of the clip's language (the language of the audio)
  CS-FLEURS           the `**embedded**` spans of custom_metadata.marked_text (xtts/train) give the
                      tags; a line without them (the test sets) gets none, and is never asked for tags
CVCodeSwitching* lines are diarization lines (custom.diarization) written to two datasets: formatted/<Dataset>/
(custom.layout_profile asr: rendered as ASR, never with speakers, kv_render WEIGHTS["layout"]["asr_turns"])
and formatted/<Dataset>_diarization/ (the diarization layouts), the same full/ text.
Numbers: CVCodeSwitching* converted clip by clip (the clip's language, or the target), into digits
and into words as in build_formatted.py; CS-FLEURS, whose sentences mix two languages, is not
converted: a line goes to the file of its format, judged with the rules of its matrix language
(no number: digits file; mixed: rejected). No events nor hesitations.

    python data/processing/clean_asr/build_formatted_codeswitching.py --datasets CVCodeSwitching CVCodeSwitchingAST CS-FLEURS
      -> formatted/CVCodeSwitching, CVCodeSwitching_diarization, CVCodeSwitchingAST, CVCodeSwitchingAST_diarization, CS-FLEURS
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
from collections import Counter

import clean_asr as C
from build_formatted import FORMATS, Numbers, Unconvertible

sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "contexts"))
import kv_render  # noqa: E402

ISO3 = {"ara": "ar", "deu": "de", "eng": "en", "fra": "fr", "ita": "it", "nld": "nl", "por": "pt", "spa": "es"}
MARK_RE = re.compile(r"\*\*(.+?)\*\*")


def tagged(segments):
    """'<fr> a b <en> c': [(lang, text)] with a tag at each language change."""
    out, last = [], None
    for lang, text in segments:
        if not text.strip():
            continue
        out.append((f"<{lang}> " if lang != last else "") + " ".join(text.split()))
        last = lang
    return " ".join(out)


def turns_text(segments, texts):
    """The full text of CVCodeSwitching* clips: a turn per clip "<S1> [0.00] <fr> text [2.74]"
    (texts: [(tag, text)] in the order of the segments; a clip with no text: its times only)."""
    speakers, out = {}, []
    for seg, (tag, text) in zip(segments, texts):
        label = speakers.setdefault(seg["speaker"], f"<S{len(speakers) + 1}>")
        text = " ".join(text.split())
        out.append(f"{label} [{seg['start']:.2f}] " + (f"<{tag}> {text} " if text else "") + f"[{seg['end']:.2f}]")
    return "\n".join(out)


def cs_fleurs_segments(meta):
    """[(lang, text)] of a CS-FLEURS line from its marked text, or None when it has none."""
    marked = meta.get("marked_text")
    if not marked:
        return None
    marked = marked.replace("\u2019", "'")             # as in the imported text
    matrix, embedded = meta["matrix_language"], meta["embedded_language"]
    out, pos = [], 0
    for m in MARK_RE.finditer(marked):
        out += [(matrix, marked[pos:m.start()]), (embedded, m[1])]
        pos = m.end()
    return out + [(matrix, marked[pos:])]


class Builder:
    def __init__(self):
        self.numbers = {}

    def rules(self, lang):
        if lang not in self.numbers:
            self.numbers[lang] = Numbers(lang)
        return self.numbers[lang]

    def formats(self, segments):
        """{format: [(lang, text)]} of the segments ((lang of the rules, tag lang, text)) in each
        number format they reach, {format: reason} for those they do not; and their source format."""
        sources = {self.rules(r).source([t]) for r, _, t in segments}
        src = "mixed" if "mixed" in sources or {"digits", "words"} <= sources else \
            "digits" if "digits" in sources else "words" if "words" in sources else "none"
        if any(self.rules(r).fmt is None for r, _, _ in segments):     # Arabic: no conversion
            return {"digits": [(tag, t) for _, tag, t in segments]}, src
        out = {}
        for fmt in FORMATS:
            try:
                out[fmt] = [(tag, self.rules(r).convert({0: t}, fmt)[0]) for r, tag, t in segments]
            except Unconvertible as e:
                out[fmt] = str(e)[:200]
        return out, src


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["CVCodeSwitching", "CVCodeSwitchingAST", "CS-FLEURS"])
    p.add_argument("--root", default=os.path.join(os.environ["DATA_FOLDER"], "nemo", "misc", "codeswitching"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    b = Builder()
    for name in args.datasets:
        # (dataset, custom added): CVCodeSwitching* also as diarization, from the same text
        targets = [(name, {})] if name == "CS-FLEURS" else \
            [(name, {"layout_profile": "asr"}), (f"{name}_diarization", {})]
        dirs = {t: os.path.join(args.root, "formatted", t) for t, _ in targets}
        for d in dirs.values():
            os.makedirs(os.path.join(d, "source"), exist_ok=True)
            os.makedirs(os.path.join(d, "full"), exist_ok=True)
        out_dir = dirs[name]
        for path in sorted(glob.glob(os.path.join(args.root, name, "*.jsonl"))):
            base = os.path.splitext(os.path.basename(path))[0]
            if base == "plan":
                continue
            full = os.path.join(out_dir, "full", base)
            if os.path.exists(full + "_digits.jsonl") and not args.overwrite:
                print(f"skip {path}: in {out_dir}/full (use --overwrite)")
                continue
            for d in dirs.values():
                src_copy = os.path.join(d, "source", os.path.basename(path))
                shutil.copyfile(path, src_copy)
            stats = Counter()
            outs = {(t, f): open(os.path.join(dirs[t], "full", f"{base}_{f}.jsonl.tmp"), "w", encoding="utf-8")
                    for t, _ in targets for f in FORMATS}
            rejected = open(f"{full}_rejected.jsonl.tmp", "w", encoding="utf-8")

            def reject(rec, reason, **kw):
                stats[reason] += 1
                r = dict(rec)
                r["custom"] = {"dataset_name": name, "rejected": reason, **kw}
                rejected.write(json.dumps(r, ensure_ascii=False) + "\n")
            for i, line in enumerate(open(src_copy, encoding="utf-8")):
                if args.limit and i >= args.limit:
                    break
                rec = json.loads(line)
                stats["lines"] += 1
                meta = rec.get("custom_metadata") or {}
                target = meta.get("target")
                custom = {"dataset_name": name, "language": "mul", "inline_tags": True,
                          "events": False, "hesitations": False, "case": "cased_punct"}
                if name == "CS-FLEURS":
                    langs = [ISO3[x] for x in meta["language"].split("-")]
                    custom["languages"] = langs
                    segs = cs_fleurs_segments(meta)
                    text = rec["conversations"][-1]["value"]
                    if segs is None:
                        custom["inline_tags"] = False
                        segs = [(meta["matrix_language"], text)]
                    elif " ".join("".join(t for _, t in segs).split()) != " ".join(text.split()):
                        reject(rec, "marked_text_differs")
                        continue
                    num = b.rules(meta["matrix_language"]).source([text])
                    if num == "mixed":
                        reject(rec, "mixed_numbers")
                        continue
                    by_format = {"words" if num == "words" else "digits": segs}
                    custom["numbers"] = num
                else:
                    custom["languages"] = sorted(set(meta["languages"]))
                    custom["diarization"] = True
                    if target:
                        custom["target"] = target
                    segs3 = [(target or s["lang"], s["lang"], s["target_text"] if target else s["text"])
                             for s in meta["segments"]]
                    by_format, custom["numbers"] = b.formats(segs3)
                audio = [t for t in rec["conversations"] if t.get("type") == "audio"]
                written = False
                for fmt, segs in by_format.items():
                    if isinstance(segs, str):
                        reject(rec, "conversion_failed", format=fmt, detail=segs)
                        continue
                    if custom.get("diarization"):
                        text = turns_text(meta["segments"], segs)
                    else:
                        text = tagged(segs) if custom["inline_tags"] else " ".join(segs[0][1].split())
                    words = " ".join(t for _, t in segs)
                    for t, extra in targets:
                        out = {"id": rec["id"], "conversations": audio + [{"from": "Assistant", "value": text, "type": "text"}],
                               "custom": {**custom, "dataset_name": t, **extra,
                                          "converted": fmt != custom["numbers"] and custom["numbers"] != "none"}}
                        if kv_render.is_empty(words, False):
                            out["custom"]["empty"] = [""]
                        outs[(t, fmt)].write(json.dumps(out, ensure_ascii=False) + "\n")
                    stats[fmt] += 1
                    written = True
                stats["kept" if written else "lost"] += 1
            for h in list(outs.values()) + [rejected]:
                h.close()
                os.replace(h.name, h.name[:-4])
            for d in dirs.values():
                json.dump(dict(stats), open(os.path.join(d, "full", f"{base}_stats.json"), "w"), indent=1)
            print(f"{name}/{base}: {dict(stats)}")


if __name__ == "__main__":
    main()
