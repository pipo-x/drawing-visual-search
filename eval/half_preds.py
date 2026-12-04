"""Keep only one half (dev / test, bench.split()) of a score_multi preds file, for tools with no half option (label_rank.py).

usage: half_preds.py <preds.json> <dev|test> <out.json>
Does not check: anything about the records beyond their unit's half; stops if nothing is kept.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as R  # noqa: E402

src, half, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.loads(Path(src).read_text())
sp = R.split()
keep = [r for r in d["preds"] if sp.get(r["unit"]) == half]
if not keep:
    sys.exit("no record kept: that is a failure, not a result")
d["preds"] = keep
Path(out).write_text(json.dumps(d))
print(f"kept {len(keep)} of the records ({half}), units {len({r['unit'] for r in keep})}")
