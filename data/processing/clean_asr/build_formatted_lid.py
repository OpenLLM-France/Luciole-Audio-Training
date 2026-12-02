"""formatted/ of VoxLingua107 language identification (Task: identify language).

    nemo/misc/{fr,en}/clean/VoxLingua_lang_identification/<split>.jsonl
        -> nemo/misc/multilang/formatted/VoxLingua_lang_identification/
             full/<split>.jsonl      a clip per line (the fr and en manifests merged, a clip once), custom.label
             rendered/train.jsonl    a kv prompt per clip
             rendered/dev.jsonl      the default prompt (answer: the tag)
             rendered/dev_mixed.jsonl

The answer is the language tag ("<fr>"), or its English name ("French") with "Language name: yes"
(kv_render.WEIGHTS["language_name"] of the lines). Never the code.

    python data/processing/clean_asr/build_formatted_lid.py [--overwrite]
"""
import argparse
import json
import os
import random
import sys

import clean_asr as C

sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "contexts"))
sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "datasets2nemo", "multilang"))
import kv_prompts  # noqa: E402
import kv_render  # noqa: E402
from voxlingua107_languages import LANGUAGES  # noqa: E402

ROOT = os.path.join(os.environ["DATA_FOLDER"], "nemo", "misc")
NAME = "VoxLingua_lang_identification"
NAMES = {code: name for code, name, _ in LANGUAGES.values()}


def line(rec, combo, rng):
    """The rendered record of a full line for a combination ({"language_name": bool})."""
    label = rec["custom"]["label"]
    answer = NAMES[label] if combo["language_name"] else f"<{label}>"
    prompt = kv_prompts.compose(rng, "identify language",
                                [("Language name", "yes" if combo["language_name"] else "no")])
    audio = next(t for t in rec["conversations"] if t.get("type") == "audio")
    return {"id": rec["id"], "conversations": [{"from": "User", "value": prompt, "type": "text"}, audio,
                                               {"from": "Assistant", "value": answer, "type": "text"}],
            "custom": {**rec["custom"], "combo": combo}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    out_dir = os.path.join(ROOT, "multilang", "formatted", NAME)
    for sub in ("full", "rendered"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    p_name = kv_render.WEIGHTS["language_name"]
    for split in ("train", "dev"):
        full = os.path.join(out_dir, "full", split + ".jsonl")
        if os.path.exists(full) and not args.overwrite:
            print(f"skip {split}: {full} exists (use --overwrite)")
            continue
        seen, recs = set(), []
        for lang in ("fr", "en"):
            for raw in open(os.path.join(ROOT, lang, "clean", NAME, split + ".jsonl"), encoding="utf-8"):
                r = json.loads(raw)
                if r["id"] in seen:
                    continue
                seen.add(r["id"])
                audio = next(t for t in r["conversations"] if t.get("type") == "audio")
                label = r["custom"]["label"]
                if label not in NAMES:
                    raise ValueError(f"{r['id']}: no name for {label!r}")
                recs.append({"id": r["id"], "conversations": [audio],
                             "custom": {"dataset_name": NAME, "language": label, "label": label}})
        with open(full, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        outs = {"train": [(split, lambda rng: rng.random() < p_name)]} if split == "train" else \
            {split: [(split, lambda rng: False), (split + "_mixed", lambda rng: rng.random() < p_name)]}
        for name, pick in outs[split]:
            n = 0
            with open(os.path.join(out_dir, "rendered", name + ".jsonl"), "w", encoding="utf-8") as f:
                for r in recs:
                    rng = random.Random(f"{name}:{r['id']}")
                    rec = line(r, {"language_name": pick(rng)}, rng)
                    n += rec["custom"]["combo"]["language_name"]
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{name}: {len(recs)} lines, Language name yes {n}")


if __name__ == "__main__":
    main()
