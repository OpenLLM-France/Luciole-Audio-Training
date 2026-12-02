"""Key-value prompts: the rules are in kv.json, this module composes and parses them for every task.

A key-value prompt is an instruction language of its own (`kv`, `fraction` of the prompts of each
composer): English, one wording per constraint, `Task: <task>` first, the other lines in random order:
  Task: transcribe            Task: translate
  Language: auto              Language: <en>
  Lowercase: yes              Source language: <de>
  Hesitations: no             Digits: yes
  Keywords: Macron, Élysée
kv.json:
  keys        per key, its values (`<tag>`: a language tag, <fr>), its default and what it means
  tasks       per task, its keys, the values it narrows (transcribe: Language auto only), the keys
              always present (`required`) and `unset_shown`: the keys a prompt that does not ask
              for them still states with their default value (never Digits: the data without a
              number constraint mixes digits and words)
  axes        the constraints of the composers ({axis: {value: {key: value}}}), for compose_*_prompts.py
  default_shown  how often a line with the default value is shown; any other value always is
  keywords    the key of a contextual biasing list, always the last line (`Keywords: a, b`)
An absent key means its default: the datasets are uniformized so that a constraint not asked for
is the default style.

    from kv_prompts import KV, compose, parse
    compose(rng, "transcribe", fields_of({"nocasepunc": "yes", "language": "source"}))
"""
import json
import os
import re

SPEC = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kv.json"), encoding="utf-8"))
KV = "kv"                                  # the instruction language of the key-value prompts
FRACTION = SPEC["fraction"]
DEFAULT_SHOWN = SPEC["default_shown"]
KEYWORDS = SPEC["keywords"] + ":"
KEYS = SPEC["keys"]
TASKS = SPEC["tasks"]
AXES = SPEC["axes"]
DEFAULTS = {key: k["default"] for key, k in KEYS.items() if "default" in k}
TAG_RE = re.compile(r"<[a-z]{2,3}>")


def is_kv(prompt):
    return prompt.lstrip().startswith("Task:")


def with_kv(weights, fraction=FRACTION):
    """{language: weight} with `kv` at fraction and the others scaled down to the rest."""
    if not fraction:
        return dict(weights)
    return {KV: fraction, **{l: w * (1 - fraction) for l, w in weights.items()}}


def valid(task, key, value):
    """True when `key: value` may be a line of a `task` prompt."""
    if task not in TASKS or key not in TASKS[task]["keys"]:
        return False
    values = TASKS[task].get("values", {}).get(key, KEYS[key]["values"])
    return value in values or ("<tag>" in values and TAG_RE.fullmatch(value) is not None)


def fields_of(constraints):
    """[(key, value)] of {axis: value} or [(axis, value)] (the `axes` of kv.json), in their order."""
    pairs = constraints.items() if isinstance(constraints, dict) else constraints
    return [item for axis, value in pairs for item in AXES[axis][value].items()]


def compose(rng, task, fields, omit=()):
    """`Task: <task>` then the [(key, value)] lines in random order: the `unset_shown` keys missing from
    fields (but those in omit) added with their default, a line with its default value shown
    DEFAULT_SHOWN of the time."""
    spec = TASKS[task]
    keys = [key for key, _ in fields]
    if len(set(keys)) < len(keys) or any(not valid(task, k, v) for k, v in fields) \
            or set(spec["required"]) - set(keys):
        raise ValueError(f"not a {task} key-value prompt: {fields}")
    fields = list(fields) + [(key, DEFAULTS[key]) for key in spec["unset_shown"] if key not in keys and key not in omit]
    lines = [f"{k}: {v}" for k, v in fields if DEFAULTS.get(k) != v or rng.random() < DEFAULT_SHOWN]
    rng.shuffle(lines)
    return "\n".join([f"Task: {task}"] + lines)


def parse(prompt):
    """(task, {key: value}, keywords) of a key-value prompt, or None when it breaks kv.json. keywords:
    the text after `Keywords:` or None."""
    if not is_kv(prompt):
        return None
    fields, keywords = {}, None
    for line in prompt.strip().split("\n"):
        key, sep, value = line.partition(": ")
        if not sep or key in fields:
            return None
        if key + ":" == KEYWORDS:
            keywords = value
        else:
            fields[key] = value
    task = fields.pop("Task")
    if any(not valid(task, k, v) for k, v in fields.items()) or set(TASKS[task]["required"]) - set(fields):
        return None
    return task, fields, keywords


def constraints(fields, axes):
    """({axis: value}, {key: value} left) of parsed fields, over the given axes of kv.json; a key of an
    axis that is missing counts as its default. None when the keys of an axis match none of its values."""
    rest, found = dict(fields), {}
    for axis in axes:
        keys = {k for block in AXES[axis].values() for k in block}
        if not keys & set(rest):
            continue
        given = {k: rest.pop(k) if k in rest else DEFAULTS.get(k) for k in keys}
        value = next((v for v, block in AXES[axis].items() if block == given), None)
        if value is None:
            return None
        found[axis] = value
    return found, rest
