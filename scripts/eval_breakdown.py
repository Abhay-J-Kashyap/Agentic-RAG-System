"""Per-dataset recall for every saved retrieval run.

constitution_qa.json acts as a NEGATIVE CONTROL: there is no Constitution in
markdown_docs/, so its true recall is 0%. Whatever it scores is the token-
overlap metric's false-positive rate. Pick the overlap threshold that drives
it toward zero without gutting the answerable sets.
"""

import collections
import glob
import json
import os

for path in sorted(glob.glob("evals/results/retrieval-*.json")):
    data = json.load(open(path, encoding="utf-8"))
    summary = data["summary"]
    by = collections.defaultdict(lambda: [0, 0])
    for row in data["rows"]:
        stats = by[row["dataset"]]
        stats[1] += 1
        if row.get("rank"):
            stats[0] += 1

    print(f"\n{os.path.basename(path)}")
    print(f"  overlap={summary['overlap_threshold']}  "
          f"recall@{summary['k']}={summary['recall_at_5']:.1%}  "
          f"mrr={summary['mrr']:.3f}")
    for name, (hits, total) in sorted(by.items()):
        flag = "  <-- negative control" if "constitution" in name else ""
        print(f"    {name:24} {hits:3}/{total:<3} = {hits/total:6.1%}{flag}")