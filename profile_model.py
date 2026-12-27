"""Parameters, MACs and latency for each variant.

  python profile_model.py --sizes 256 512 --json tables/profile.json
Latency: median of 100 forward passes after 20 warm-up passes, batch 1, fp32.
Report the GPU model and driver with the numbers.
"""
import argparse
import json
import platform
import time

import torch

from pgrnet.model import PGRNet, count_params

p = argparse.ArgumentParser()
p.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
p.add_argument("--modes", nargs="+", default=["full", "residual_only", "physics_only"])
p.add_argument("--base", type=int, default=32); p.add_argument("--depth", type=int, default=4)
p.add_argument("--runs", type=int, default=100); p.add_argument("--warmup", type=int, default=20)
p.add_argument("--json", required=True)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
try:
    from thop import profile as thop_profile
except ImportError:
    thop_profile = None
res = {"device": torch.cuda.get_device_name(0) if dev == "cuda" else platform.processor() or "cpu",
       "torch": torch.__version__, "rows": []}
for mode in a.modes:
    m = PGRNet(base=a.base, depth=a.depth, mode=mode).to(dev).eval()
    n_params = count_params(m)
    for s in a.sizes:
        x = torch.rand(1, 3, s, s, device=dev)
        macs = thop_profile(m, inputs=(x,), verbose=False)[0] if thop_profile else None
        with torch.no_grad():
            for _ in range(a.warmup):
                m(x)
            ts = []
            for _ in range(a.runs):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter(); m(x)
                if dev == "cuda":
                    torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
        ts.sort()
        row = {"mode": mode, "size": s, "params_M": n_params / 1e6,
               "GMACs": macs / 1e9 if macs else None, "latency_ms_median": 1000 * ts[len(ts) // 2]}
        res["rows"].append(row); print(row)
json.dump(res, open(a.json, "w"), indent=1)
