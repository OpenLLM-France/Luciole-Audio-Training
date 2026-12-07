"""formatted/ of VoxLingua107 language identification (<no_text><language_tags>).

    nemo/misc/{fr,en}/clean/VoxLingua_lang_identification/<split>.jsonl
        -> nemo/misc/multilang/formatted/VoxLingua_lang_identification/
             full/<split>.jsonl      a clip per line (the fr and en manifests merged, a clip once), custom.label
             rendered/train.jsonl    the prompt per clip
             rendered/dev.jsonl

The prompt (transcribe_prompt.py): <source><auto>, <no_text><language_tags><no_speakers><no_timestamps>,
the style by default; the answer is the language tag ("<fr>", "<ja>").

    python data/processing/clean_asr/build_formatted_lid.py [--overwrite]
"""
import argparse
import json
import os
import sys

import clean_asr as C

sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "contexts"))
sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "datasets2nemo", "multilang"))
import transcribe_prompt as TP  # noqa: E402
from voxlingua107_languages import LANGUAGES  # noqa: E402

ROOT = os.path.join(os.environ["DATA_FOLDER"], "nemo", "misc")
NAME = "VoxLingua_lang_identification"
NAMES = {code: name for code, name, _ in LANGUAGES.values()}


PROMPT = TP.compose({"text": False, "language_tags": True})


def line(rec):
    """The rendered record of a full line."""
    audio = next(t for t in rec["conversations"] if t.get("type") == "audio")
    return {"id": rec["id"], "conversations": [{"from": "User", "value": PROMPT, "type": "text"}, audio,
                                               {"from": "Assistant", "value": TP.format_line(rec['custom']['label']),
                                                "type": "text"}],
            "custom": rec["custom"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    out_dir = os.path.join(ROOT, "multilang", "formatted", NAME)
    for sub in ("full", "rendered"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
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
        with open(os.path.join(out_dir, "rendered", split + ".jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(line(r), ensure_ascii=False) + "\n")
        print(f"{split}: {len(recs)} lines")


if __name__ == "__main__":
    main()
