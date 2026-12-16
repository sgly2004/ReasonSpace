"""Rebuild only the CP2 task/uncertainty groups from the published traces."""
from collections import defaultdict
import json

import numpy as np

from data import dump, read_rows
from evaluate import OUT, group_keys, uncertainty
from metrics import answers


def rebuild(path):
    original = json.loads(path.read_text())
    old = original["answers"]
    traces = read_rows(path.with_name(path.name.replace("-metrics.json", "-traces.gz")))
    groups = defaultdict(list)
    for row in traces:
        candidates = np.arange(2**len(row["q"]))
        t, p = [np.isin(candidates,row[key][-1]) for key in ("true","pred")]
        assert uncertainty(t) == row["uncertainty"]
        for key in group_keys(row,row["length"]):
            groups[key].append((t,p))
    updated = {key:answers(items) for key,items in groups.items()}
    for key in old.keys() & updated.keys():
        assert old[key] == updated[key], key
    for key, value in old.items():
        if key.startswith(("variant_", "change_Q", "L")):
            updated[key] = value
    for prefix in ["", "2-", "4-", "8-", "16-"]:
        expected = old["all" if not prefix else "length"+prefix[:-1]]["n"]
        for axis in ("task_", "uncertainty_"):
            assert sum(v["n"] for k,v in updated.items() if k.startswith(prefix+axis)) == expected
    original["answers"] = updated
    dump(path,original)
    print(path.stem, updated["uncertainty_free"]["n"],updated["uncertainty_free"]["exact"])


if __name__ == "__main__":
    for path in sorted(OUT.glob("*-metrics.json")):
        rebuild(path)
