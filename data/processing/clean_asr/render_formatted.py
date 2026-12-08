"""formatted/<Dataset>/full/ -> training manifests: each line rendered in combinations of the
prompt settings drawn among those it allows (data/contexts/kv_render.py), with its prompt
(data/contexts/transcribe_prompt.py; its <source> line drawn by kv_render.draw_source).

    full/<name>_digits.jsonl + full/<name>_words.jsonl -> rendered/<name>.jsonl

--copies K,N:K,...: the lines per full line, by its number of combinations (kv_render.n_combinations):
the first K below the first N, then K from N on (default 1,5:2,25:4: uncased read speech and Arabic
1 line, cased read speech 2, speech with events and hesitations 4). The combinations of a line are
drawn one by one without replacement from all those it allows (kv_render.pool: number format
included, the digits and the words file give one each), each weighted by the product of
kv_render.WEIGHTS over its axes (per file: --weights, conf/render_weights.yaml) (numbers in words: 0.3 on a line with numbers, 0.01 on a line with
none). A line rendered empty (nothing to transcribe) is kept --empty-fraction of the time
(clean_asr.py empty_fraction), always in _nonspeech / _silence files (silence_empty_fraction).
Every rendered line is checked (kv_render.check: case, punctuation, events,
hesitations, language tags, numbers); a line that breaks its prompt is not written, counted.
The draws are seeded by the line: the same output on every run.

dev / test files give two files each, every line once, no empty line:
rendered/<name>.jsonl all the values by default (the quality of the transcription; a source
in lowercase keeps its case, a line whose numbers do not go into digits keeps them in words, stated) and rendered/<name>_mixed.jsonl one combination drawn from its
pool (the respect of the constraints).

    python data/processing/clean_asr/render_formatted.py $DATA_FOLDER/nemo/asr/fr/formatted/CFPP2000 --lang fr
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from collections import Counter

import clean_asr as C

sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "contexts"))
import kv_render  # noqa: E402


EVAL_RE = re.compile(r"(dev|test|validation)(_|\b)")       # dev, test, test_read, validation


def key(combo, fmt):
    layout = "+".join(k for k in ("text", "speakers", "timestamps") if combo[k])
    source = "auto" if not combo.get("source") else f"{len(combo['source'])} languages"
    return (combo["events"], combo["hesitations"], combo["case"], combo["language_tags"], fmt, layout, source)


def with_duration(d):
    """The custom of a full line with the duration of its audio (kv_render: ASR timestamps)."""
    audio = next((t for t in d["conversations"] if t.get("type") == "audio"), {})
    return {**d["custom"], "duration": audio.get("duration")}


def copies_rule(spec):
    """"1,5:2,25:4" -> [(0, 1), (5, 2), (25, 4)]: (from that many combinations, lines)."""
    first, *steps = spec.split(",")
    return [(0, int(first))] + [(int(n), int(k)) for n, k in (x.split(":") for x in steps)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset_dir", help="formatted/<Dataset> (with full/)")
    p.add_argument("--lang", help="the language of the texts, for the checks of the hesitations and "
                   "numbers (none: not checked; code-switching, whose numbers build checked per clip)")
    p.add_argument("--copies", default="1,5:2,25:4", type=copies_rule)
    p.add_argument("--empty-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--language-tags", type=float, help="how often language tags are asked for "
                   "(default: kv_render.WEIGHTS)")
    p.add_argument("--weights", default=kv_render.WEIGHT_OVERRIDES_PATH,
                   help="the per-file weights over kv_render.WEIGHTS (default: conf/render_weights.yaml)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    overrides = kv_render.load_overrides(args.weights)
    dataset_dir = os.path.normpath(os.path.abspath(args.dataset_dir))
    # "<language>/<Dataset>": the directory above formatted/ and the dataset's
    file_prefix = f"{os.path.basename(os.path.dirname(os.path.dirname(dataset_dir)))}/{os.path.basename(dataset_dir)}"

    hesitations = [form for form, _ in C.Disfluencies.forms(args.lang)] if args.lang else []
    fmt = C.NumberFormat(args.lang) if args.lang and C.has_numbers_rules(args.lang) else None
    analyse = fmt.analyse if fmt else None
    out_dir = os.path.join(args.dataset_dir, "rendered")
    os.makedirs(out_dir, exist_ok=True)
    for digits_path in sorted(glob.glob(os.path.join(args.dataset_dir, "full", "*_digits.jsonl"))):
        name = os.path.basename(digits_path)[:-len("_digits.jsonl")]
        weights = kv_render.weights_for(f"{file_prefix}/{name}", overrides)
        if weights != kv_render.WEIGHTS:
            print(f"{file_prefix}/{name}: weights {[a for a in weights if weights[a] != kv_render.WEIGHTS[a]]} "
                  f"from {args.weights}", flush=True)
        if args.language_tags is not None:
            weights["language_tags"] = args.language_tags
        words = {}
        words_path = digits_path[:-len("_digits.jsonl")] + "_words.jsonl"
        if os.path.exists(words_path):
            for line in open(words_path, encoding="utf-8"):
                d = json.loads(line)
                words[line_key(d)] = d
        with open(digits_path, encoding="utf-8") as fin:
            sources = [("digits", json.loads(line)) for line in fin]
        seen = {line_key(d) for _, d in sources}
        sources += [("words", d) for k, d in words.items() if k not in seen]   # lines in the words file only
        if EVAL_RE.match(name):
            # dev / test: every line once, all the values by default (the case of the source when it
            # has no other: quality of the transcription), and once in a combination drawn from its
            # pool (respect of the constraints); no empty line
            render_file(args, out_dir, name, sources, words, 0.0, hesitations, analyse, weights,
                        lambda rng, d, formats: [{**c, "numbers": formats[0]}
                                                 for c in [kv_render.default_combination(
                                                     with_duration(d), d["conversations"][-1]["value"])] if c])
            render_file(args, out_dir, f"{name}_mixed", sources, words, 0.0, hesitations, analyse, weights,
                        lambda rng, d, formats: kv_render.draw(rng, with_duration(d), d["conversations"][-1]["value"],
                                                               1, formats, weights))
            continue
        empty_fraction = 1.0 if "_nonspeech" in name or "_silence" in name else args.empty_fraction

        def train_draw(rng, d, formats):
            n = kv_render.n_combinations(with_duration(d), formats, d["conversations"][-1]["value"])
            return kv_render.draw(rng, with_duration(d), d["conversations"][-1]["value"],
                                  [k for start, k in args.copies if n >= start][-1], formats, weights)
        render_file(args, out_dir, name, sources, words, empty_fraction, hesitations, analyse, weights, train_draw)


def line_key(d):
    """A line of full/ (ids are not unique: FLEURS gives the sentence id to every speaker)."""
    audio = [t for t in d["conversations"] if t.get("type") == "audio"]
    return d["id"], json.dumps(audio, sort_keys=True)


def render_file(args, out_dir, name, sources, words, empty_fraction, hesitations, analyse, weights, draw):
    """rendered/<name>.jsonl: the combinations draw(rng, line, formats) gives each line."""
    path = os.path.join(out_dir, f"{name}.jsonl")
    if os.path.exists(path) and not args.overwrite:
        print(f"skip {path}: exists (use --overwrite)")
        return
    stats, combos, examples = Counter(), Counter(), []
    with open(os.path.join(out_dir, f"{name}.jsonl.tmp"), "w", encoding="utf-8") as fout:
        for first_fmt, d in sources:
            k = line_key(d)
            rng = random.Random(f"{args.seed}|{k[0]}|{k[1]}")
            stats["lines"] += 1
            formats = ("digits", "words") if first_fmt == "digits" and k in words else (first_fmt,)
            drawn = [c for c in draw(rng, d, formats) if c["numbers"] in formats]
            stats["no combination"] += not drawn
            for combo in drawn:
                fmt_name = combo["numbers"]
                rec = d if fmt_name == first_fmt else words[k]
                text = rec["conversations"][-1]["value"]
                custom = with_duration(rec)
                if "source" not in combo:
                    combo = {**combo, "source": kv_render.draw_source(rng, custom, weights)}
                out_text = kv_render.render(text, custom, combo)
                if out_text == "" and rng.random() >= empty_fraction:
                    stats["empty dropped"] += 1
                    continue
                bad = kv_render.check(out_text, combo, fmt_name, hesitations, analyse,
                                      diarization=bool(custom.get("diarization")))
                if bad:
                    for b in bad:
                        stats[f"check {b}"] += 1
                    if len(examples) < args.examples:
                        examples.append((bad, combo, text[:200], out_text[:200]))
                    continue
                out = json.loads(json.dumps(rec))
                audio = [t for t in out["conversations"] if t.get("type") == "audio"]
                out["conversations"] = [{"from": "User", "value": kv_render.prompt(rng, combo, fmt_name, custom, out_text),
                                         "type": "text"}] + audio + \
                    [{"from": "Assistant", "value": out_text, "type": "text"}]
                out["custom"] = {**rec["custom"], "combo": combo}
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                stats["written"] += 1
                stats["empty"] += out_text == ""
                combos[key(combo, fmt_name)] += 1
    os.replace(os.path.join(out_dir, f"{name}.jsonl.tmp"), os.path.join(out_dir, f"{name}.jsonl"))
    print(f"{name}: {dict(stats)}")
    for b, combo, src, out_text in examples:
        print(f"  CHECK {b} {combo}\n    full: {src!r}\n    out:  {out_text!r}")
    axes = Counter()
    for (e, h, case, tags, f, layout, source), n in combos.items():
        axes[f"layout={layout}"] += n
        axes[f"source={source}"] += n
        axes[f"events={e}"] += n
        axes[f"hesitations={h}"] += n
        axes[f"case={case}"] += n
        axes[f"tags={tags}"] += n
        axes[f"numbers={f}"] += n
    print("  " + ", ".join(f"{k}: {v}" for k, v in sorted(axes.items())))

if __name__ == "__main__":
    main()
