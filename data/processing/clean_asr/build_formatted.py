"""formatted/<Dataset>/full/: every line of a dataset with all its markers, from its source, for
data/contexts/kv_render.py to render in any combination of the key-value constraints.

    <root>/<input of the config>   ->  <out>/<Dataset>/source/          the input files (and the .tsv
                                                                         the filters read), copied
                                       <out>/<Dataset>/full/<name>_digits.jsonl   numbers in digits
                                       <out>/<Dataset>/full/<name>_words.jsonl    numbers in words
                                       <out>/<Dataset>/full/<name>_rejected.jsonl the lines lost, why
                                       <out>/<Dataset>/full/<name>_stats.json

Each input line goes through the filters of the dataset's config (conf/<lang>.yaml) once per
output of clean_asr.py the dataset lists (base, events, disfluencies, events_disfluencies: the
markers each keeps), as clean_asr.py does; with `recased` in the filters, `finish` runs also before
the markers (the recase model's sentence breaks, "les. Que", hide repeats from the disfluency
model). The texts of the outputs are aligned word by word and written once, each span they differ
on as its alternatives (kv_render.py: {h:...|...}, {e:...|...}, {eh:...|...|...|...}): rendering a
combination of markers gives back the exact clean_asr.py text, checked for every line.

Numbers (clean_asr.py NumberFormat, build_numbers.py ToDigits / ToWords): a line with no number is
in both files; a line with numbers in the file of its format as it is, and in the other one when the
conversion of every output text gets it right (one conversion from the source, never back); a
line mixing both formats in each file whose conversion makes it whole. No prompt is written: the
renderer composes it. Arabic: no number rules, the digits file only.

A translation (conf/ast.yaml, a dataset "<source>-<target>/<Dataset>") goes to
<root>/<source>-<target>/formatted/<Dataset>/: its numbers are those of the target language, and
`custom.target` names it (`language`: the audio's, that of the language tags).

`custom`: dataset_name, language, events / hesitations ("annotated": an output keeps them and the
filters have the one that handles them; "absent": an output keeps them but no filter handles them,
read speech: the output is the base text, never computed; false: no output keeps them),
case (cased_punct, lower_punct, lower_nopunct: from the base text, as ChoosePrompt decides it),
numbers (none, digits, words: the source format), converted, unavailable (the outputs that dropped
the line, "" for base, "e", "h", "eh"), empty (the outputs whose text is empty, kept here: the
renderer keeps a fraction of them), nonspeech_spans (a mixed nonspeech line: custom.nonspeech.spans of
build_nonspeech.py, the regions of its clip, None when unknown).

The _max30 inputs (the same speech cut under 30 s) and the _silence ones (in _nonspeech) are skipped (--skip).

rejected (`custom.rejected`): clean:<filter> (dropped by a filter of every output), markup_chars
(a text with { } |), markup_mismatch (an output not given back), mixed_numbers / conversion_failed
(`custom.format`: the file it is missing from, `custom.detail`): a line with a format is
missing from that file only. _stats.json: lines (of the input), kept (in at least one file), lost
(in none), <format> (in that file), and one count per rejection (a line per file).

    python data/processing/clean_asr/build_formatted.py data/processing/clean_asr/conf/fr.yaml --datasets CFPP2000 --out tmp/formatted_full/fr
"""
import argparse
import difflib
import glob
import itertools
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict

from tqdm import tqdm

import clean_asr as C
from build_numbers import ToDigits, ToWords, Unconvertible

sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "contexts"))
import kv_render  # noqa: E402

VERSIONS = {"base": (False, False), "events": (True, False), "disfluencies": (False, True),
            "events_disfluencies": (True, True)}
UNAVAILABLE_KEY = {(False, False): "", (True, False): "e", (False, True): "h", (True, True): "eh"}
FORMATS = ("digits", "words")


def source_copy(specs, inputs, root, source_dir, dry_run):
    """Copy the inputs and the files the filter params name to source_dir; the specs reading the copies."""
    copied = {}

    def copy(rel):
        src = os.path.join(root, rel)
        dst = os.path.join(source_dir, os.path.basename(src))
        if not dry_run and not os.path.exists(dst):
            os.makedirs(source_dir, exist_ok=True)
            shutil.copy2(src, dst)
        copied[rel] = dst
        return dst

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str) and "/" in x and os.path.isfile(os.path.join(root, x)):
            return copy(x)
        return x
    specs = walk(specs)
    paths = [copy(os.path.relpath(p, root)) for p in inputs]
    # the durations of the mixed nonspeech files (build_nonspeech.py), read by every fill_duration
    extra = [copy(os.path.relpath(t, root)) for p in inputs
             for t in glob.glob(os.path.join(os.path.dirname(p), "*_nonspeech_durations.tsv"))]
    return specs, paths, sorted(set(extra))


def finish_first(specs, blocks):
    """`finish` also before the markers when the filters hold `recased` (fix_spurious_caps)."""
    names = [C.spec_name(s) for s in specs]
    if "fix_spurious_caps" not in names:
        return specs
    markers = [i for i, n in enumerate(names) if n in ("normalize_interjections", "events", "disfluencies",
                                                        "disfluency_model")]
    if not markers:
        return specs                                 # finish runs once, at the end
    first = markers[0]
    return specs[:first] + list(C.resolve_filters(["finish"], blocks)) + specs[first:]


def run_chunk(chunk, filters, seed, nocasepunc, lowercase):
    """{lineno: (record, None) or (None, dropping filter label)} of the chunk through the filters."""
    alive = []
    for lineno, line in chunk:
        rec = json.loads(line)
        s = C.Sample(rec, C.record_rng(seed, rec, lineno), nocasepunc, lowercase)
        s.numbers_rng, s.lineno = None, lineno
        alive.append(s)
    out = {}
    for f in filters:
        if hasattr(f, "prepare"):
            f.prepare(alive)
        kept = []
        for s in alive:
            if f(s):
                kept.append(s)
            else:
                out[s.lineno] = (None, f.label)
        alive = kept
    for s in alive:
        out[s.lineno] = (s, None)
    return out


def align(versions):
    """The marked text of {(events, hesitations): text} (None: unavailable), or None when a text
    has { } |. The richest text is the reference; a word kept by every other text is an anchor,
    the words between two anchors a span written as its alternatives."""
    texts = {k: v for k, v in versions.items() if v is not None}
    if any(re.search(r"[{}|]", t) for t in texts.values()):
        return None
    ref_key = max(texts, key=lambda k: (k[0] + k[1], k))
    ref = texts[ref_key].split()
    maps = {}
    for k, t in texts.items():
        toks = t.split()
        m = {}
        for a, b, n in difflib.SequenceMatcher(None, ref, toks, autojunk=False).get_matching_blocks():
            m.update((a + d, b + d) for d in range(n))
        maps[k] = (toks, m)
    anchors = [i for i in range(len(ref)) if all(i in m for _, m in maps.values())]
    out, prev = [], {k: -1 for k in texts}
    for i in anchors + [len(ref)]:
        gap = {k: " ".join(maps[k][0][prev[k] + 1:(maps[k][1][i] if i < len(ref) else len(maps[k][0]))])
               for k in texts}
        if len(set(gap.values())) > 1:
            out.append(span(gap))
        elif gap[ref_key]:
            out.append(gap[ref_key])
        if i < len(ref):
            out.append(ref[i])
            prev = {k: maps[k][1][i] for k in texts}
    return " ".join(x for x in out if x)


def span(gap):
    """The alternatives of one span: {h:with|without}, {e:with|without} or {eh:both|events|hesitations|none}."""
    def same(axis):            # the other axis never changes the text
        groups = defaultdict(set)
        for (e, h), t in gap.items():
            groups[h if axis == "h" else e].add(t)
        return all(len(g) == 1 for g in groups.values())
    get = lambda k: gap.get(k, "")
    if same("h"):
        with_, without = ({t for (e, h), t in gap.items() if h} or {""}).pop(), \
            ({t for (e, h), t in gap.items() if not h} or {""}).pop()
        return "{h:%s|%s}" % (with_, without)
    if same("e"):
        with_, without = ({t for (e, h), t in gap.items() if e} or {""}).pop(), \
            ({t for (e, h), t in gap.items() if not e} or {""}).pop()
        return "{e:%s|%s}" % (with_, without)
    return "{eh:%s|%s|%s|%s}" % (get((True, True)), get((True, False)), get((False, True)), get((False, False)))


def case_of(sample):
    """The case of a line, as ChoosePrompt decides it from its base text."""
    if C.is_uncased(sample) or C.is_long_unpunctuated(sample):
        return "lower_nopunct"
    if sample.lowercase and C.is_lowercase_punctuated(sample.text):
        return "lower_punct"
    return "cased_punct"


class Numbers:
    def __init__(self, lang):
        self.fmt = C.NumberFormat(lang) if C.has_numbers_rules(lang) else None
        self.to = {"words": ToWords(lang), "digits": ToDigits(lang)} if self.fmt else {}

    def source(self, texts):
        """none, digits, words or mixed: the numbers of the line's texts."""
        if self.fmt is None:
            return "none"
        d = w = False
        for t in texts:
            a, b = self.fmt.analyse(t)
            d, w = d or a, w or b
        return "mixed" if d and w else "digits" if d else "words" if w else "none"

    def convert(self, texts, target):
        """{key: text} in the target format, or raise Unconvertible."""
        out = {}
        for k, t in texts.items():
            if t is None:
                out[k] = None
                continue
            d, w = self.fmt.analyse(t)
            if not (d or w) or (target == "digits" and not w) or (target == "words" and not d):
                out[k] = t
                continue
            new = self.to[target](t)
            d, w = self.fmt.analyse(new)
            if new == t or (target == "words" and d) or (target == "digits" and (w or not d)):
                raise Unconvertible(f"still mixed: {new[:120]!r}")
            out[k] = new
        return out


def build_file(path, outdir, chains, markers, cfg_line, lang, name, numbers, limit, stats, target=None):
    """One input file: its full lines, per number format, and its rejected lines."""
    base_name = os.path.splitext(os.path.basename(path))[0]
    outs = {f: open(os.path.join(outdir, f"{base_name}_{f}.jsonl.tmp"), "w", encoding="utf-8") for f in FORMATS}
    rejected = open(os.path.join(outdir, f"{base_name}_rejected.jsonl.tmp"), "w", encoding="utf-8")
    seed, nocasepunc, lowercase = cfg_line
    has = markers
    examples = defaultdict(list)

    def reject(rec, reason, **kw):
        stats[reason] += 1
        rec = dict(rec)
        rec["custom"] = {**(rec.get("custom") or {}), "dataset_name": name, "rejected": reason, **kw}
        rejected.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(path, encoding="utf-8") as fin:
        lines = enumerate(tqdm(fin, desc=os.path.basename(path), unit=" lines", leave=False))
        if limit:
            lines = itertools.islice(lines, limit)
        while chunk := list(itertools.islice(lines, C.CHUNK_SIZE)):
            results = {v: run_chunk(chunk, filters, seed, nocasepunc, lowercase) for v, filters in chains.items()}
            for lineno, line in chunk:
                stats["lines"] += 1
                got = {v: results[v][lineno] for v in chains}
                kept = {v: s for v, (s, _) in got.items() if s is not None}
                if not kept:
                    labels = sorted({lab for _, lab in got.values()})
                    reject(json.loads(line), f"clean:{labels[0]}" if len(labels) == 1 else "clean:" + "+".join(labels))
                    stats["lost"] += 1
                    continue
                texts = {v: (s.text if s is not None else None) for v, (s, _) in got.items()}
                first = kept[min(kept, key=lambda v: (v[0] + v[1], v))]
                base = kept.get((False, False)) or first
                rec = first.rec
                src_numbers = numbers.source([t for t in texts.values() if t is not None])
                custom = {"dataset_name": name, "language": lang, **({"target": target} if target else {}),
                          **has, "case": case_of(base),
                          "numbers": "none" if src_numbers == "none" else src_numbers}
                ns = (rec.get("custom") or {}).get("nonspeech")
                if ns:          # a mixed nonspeech line: its regions (None: unknown, no timestamps)
                    custom["nonspeech_spans"] = ns.get("spans")
                written = False
                unavailable = [UNAVAILABLE_KEY[v] for v, t in texts.items() if t is None]
                if unavailable:
                    custom["unavailable"] = unavailable
                    stats["unavailable " + ",".join(sorted(unavailable))] += 1
                for fmt in (FORMATS if numbers.fmt else ("digits",)):
                    try:
                        conv = texts if src_numbers in ("none", fmt) or numbers.fmt is None else \
                            numbers.convert(texts, fmt)
                    except Unconvertible as e:
                        reject(rec, "mixed_numbers" if src_numbers == "mixed" else "conversion_failed",
                               format=fmt, detail=str(e)[:200])
                        continue
                    marked = align(conv)
                    if marked is None:
                        reject(rec, "markup_chars", format=fmt)
                        continue
                    wrong = [v for v, t in conv.items() if t is not None
                             and kv_render.strip_markup(marked, *v) != " ".join(t.split())]
                    if wrong:
                        reject(rec, "markup_mismatch", format=fmt, detail=str(wrong))
                        if len(examples["markup_mismatch"]) < 3:
                            examples["markup_mismatch"].append((conv, marked))
                        continue
                    out = json.loads(json.dumps(rec))
                    out["conversations"] = [t for t in out["conversations"] if t.get("type") == "audio"] + \
                        [{"from": "Assistant", "value": marked, "type": "text"}]
                    out["custom"] = {**custom, "converted": conv != texts}
                    empty = kv_render.empty_keys(marked, custom.get("unavailable", ()))
                    if empty:
                        out["custom"]["empty"] = empty
                        stats[f"{fmt} empty " + ",".join(empty)] += 1
                    outs[fmt].write(json.dumps(out, ensure_ascii=False) + "\n")
                    stats[f"{fmt}"] += 1
                    written = True
                    stats[f"{fmt} converted"] += conv != texts
                    if len(examples[fmt]) < 2 and "{" in marked:
                        examples[fmt].append(marked)
                stats["kept" if written else "lost"] += 1
    for f, h in list(outs.items()) + [("rejected", rejected)]:
        h.close()
        os.replace(h.name, h.name[:-4])
    return examples


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="conf/<lang>.yaml of clean_asr.py")
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--out", help="output root (default: <config root>/formatted)")
    p.add_argument("--limit", type=int, default=0, help="lines per input file")
    p.add_argument("--skip", nargs="*", default=["_max30", "_silence"], help="input files whose name contains one of these")
    p.add_argument("--only", help="only the input files whose name contains this (e.g. _nonspeech)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = C.load_config(args.config)
    root = os.path.expandvars(cfg["root"])
    blocks, seed = cfg.get("blocks") or {}, cfg.get("seed", 0)
    config_lang = (cfg.get("compositional") or {}).get("audio_language") \
        or os.path.splitext(os.path.basename(args.config))[0]
    number_rules = {}
    for name in args.datasets:
        d = cfg["datasets"][name]
        if "/" in name:                     # a translation, "<source>-<target>/<Dataset>" (conf/ast.yaml)
            pair, ds = name.split("/", 1)
            lang, target = pair.split("-")
            out_dir = os.path.join(os.path.abspath(args.out), name) if args.out else \
                os.path.join(root, pair, "formatted", ds)
        else:
            lang, target = config_lang, None
            out_dir = os.path.join(os.path.abspath(args.out or os.path.join(root, "formatted")), name)
        if (target or lang) not in number_rules:
            number_rules[target or lang] = Numbers(target or lang)
        numbers = number_rules[target or lang]
        outputs = d.get("outputs") or ["base"]
        inputs = d["input"] if isinstance(d["input"], list) else [d["input"]]
        paths = sorted({q for pat in inputs for q in glob.glob(os.path.join(root, pat))})
        paths = [q for q in paths if not any(x in os.path.basename(q) for x in args.skip)
                 and (args.only is None or args.only in os.path.basename(q))]
        full_dir = os.path.join(out_dir, "full")
        if not args.overwrite:
            done = [q for q in paths if os.path.exists(os.path.join(
                full_dir, os.path.splitext(os.path.basename(q))[0] + "_digits.jsonl"))]
            for q in done:
                print(f"skip {q}: in {full_dir} (use --overwrite)")
            paths = [q for q in paths if q not in done]
        if not paths:
            continue
        os.makedirs(full_dir, exist_ok=True)
        specs = finish_first(list(C.resolve_filters(d["filters"], blocks)), blocks)
        specs, paths, extra = source_copy(specs, paths, root, os.path.join(out_dir, "source"), False)
        ctx = {"tag_tables": cfg.get("tag_tables", {}), "tags": cfg.get("tags", []),
               "extra_lengths": C._read_lengths(extra)}
        dctx = {**ctx, "dataset": name, "inputs": paths, "root": root}
        names = {C.spec_name(s) for s in specs}
        handled = {"events": "events" in names, "hesitations": bool(names & {"disfluencies", "disfluency_model"})}
        listed = {"events": any("events" in C.OUTPUTS[o] for o in outputs),
                  "hesitations": any("disfluencies" in C.OUTPUTS[o] for o in outputs)}
        markers = {m: ("annotated" if handled[m] else "absent") if listed[m] else False for m in listed}
        chains = {}
        for o in outputs:
            e, h = VERSIONS[o]
            if (e and markers["events"] != "annotated") or (h and markers["hesitations"] != "annotated"):
                continue                          # the text of an output without that marker
            keep = C.OUTPUTS[o]
            overrides = {f: {"mode": "keep"} for f, m in C.MARKER_FILTERS.items() if m in keep}
            chains[VERSIONS[o]] = C.build_filters(specs, dctx, overrides)
        for path in paths:
            stats = Counter()
            ex = build_file(path, full_dir, chains, markers, (seed, d.get("nocasepunc", False), d.get("lowercase", False)),
                            lang, name, numbers, args.limit, stats, target)
            base_name = os.path.splitext(os.path.basename(path))[0]
            json.dump(dict(stats), open(os.path.join(full_dir, f"{base_name}_stats.json"), "w"), indent=1)
            print(f"{name}/{base_name}: {dict(stats)}")
            for k, v in ex.items():
                for e in v:
                    print(f"  [{k}] {str(e)[:300]}")


if __name__ == "__main__":
    main()
