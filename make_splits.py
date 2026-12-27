"""Make fixed, non-overlapping splits.

UIEB: the common protocol trains on 800 pairs and tests on the other 90 (T90).
Many papers also pick the checkpoint on T90, which leaks the test set into
model selection. Here 100 of the 800 training pairs are held out for validation,
so T90 is touched only once, at the end.

  python make_splits.py --names-dir data/UIEB/raw-890 --test 90 --val 100 --prefix splits/uieb
"""
import argparse
import os
import random

from pgrnet.data import list_names

p = argparse.ArgumentParser()
p.add_argument("--names-dir", required=True)
p.add_argument("--test", type=int, default=90)
p.add_argument("--val", type=int, default=100)
p.add_argument("--test-list", default=None, help="use an official test list instead of a random one")
p.add_argument("--seed", type=int, default=2026)
p.add_argument("--prefix", required=True)
a = p.parse_args()

names = list_names(a.names_dir)
rng = random.Random(a.seed)
if a.test_list:
    test = [l.strip() for l in open(a.test_list) if l.strip()]
    rest = [n for n in names if n not in set(test)]
else:
    shuffled = names[:]; rng.shuffle(shuffled)
    test, rest = sorted(shuffled[:a.test]), shuffled[a.test:]
rng.shuffle(rest)
val, train = sorted(rest[:a.val]), sorted(rest[a.val:])
assert not (set(test) & set(val)) and not (set(test) & set(train)) and not (set(val) & set(train))
os.makedirs(os.path.dirname(a.prefix) or ".", exist_ok=True)
for tag, lst in (("train", train), ("val", val), ("test", test)):
    open(f"{a.prefix}_{tag}.txt", "w").write("\n".join(lst) + "\n")
print(f"train {len(train)}  val {len(val)}  test {len(test)}")
