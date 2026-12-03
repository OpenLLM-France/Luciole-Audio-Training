"""formatted/ of VoxCeleb speaker verification (Task: verify speaker).

    nemo/misc/multilang/context/VoxCeleb/chat/<split>.jsonl
        -> nemo/misc/multilang/formatted/VoxCeleb/rendered/<split>.jsonl

Two clips after the prompt "Task: verify speaker"; the answer is "yes" when one person speaks in
both (the same VoxCeleb speaker id in the line id, "id02292_..._00005__id06211_..._00052"), else
"no". The task has no key: dev and test have a single version.

    python data/processing/clean_asr/build_formatted_speaker.py [--overwrite]
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter

import clean_asr as C

sys.path.insert(0, os.path.join(C.REPO_ROOT, "data", "contexts"))
import kv_prompts  # noqa: E402

ROOT = os.path.join(os.environ["DATA_FOLDER"], "nemo", "misc", "multilang")
SPEAKER_RE = re.compile(r"(id\d{5})_")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    out_dir = os.path.join(ROOT, "formatted", "VoxCeleb", "rendered")
    os.makedirs(out_dir, exist_ok=True)
    for split in ("train", "dev", "test"):
        path = os.path.join(out_dir, split + ".jsonl")
        if os.path.exists(path) and not args.overwrite:
            print(f"skip {split}: {path} exists (use --overwrite)")
            continue
        stats = Counter()
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            for line in open(os.path.join(ROOT, "context", "VoxCeleb", "chat", split + ".jsonl"), encoding="utf-8"):
                d = json.loads(line)
                speakers = SPEAKER_RE.findall(d["id"])
                audio = [t for t in d["conversations"] if t.get("type") == "audio"]
                if len(speakers) != 2 or len(audio) != 2:
                    stats["rejected"] += 1
                    continue
                answer = "yes" if speakers[0] == speakers[1] else "no"
                rng = random.Random(d["id"])
                rec = {"id": d["id"],
                       "conversations": [{"from": "User", "value": kv_prompts.compose(rng, "verify speaker", []),
                                          "type": "text"}] + audio +
                                        [{"from": "Assistant", "value": answer, "type": "text"}],
                       "custom": {"dataset_name": "VoxCeleb", "language": "mul", "same_speaker": answer == "yes"}}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats[answer] += 1
        os.replace(path + ".tmp", path)
        print(f"{split}: {dict(stats)}")


if __name__ == "__main__":
    main()
