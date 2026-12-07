"""ensemble projection onto the optimised change against two random nulls, per basin and lead.
Projection of each ECMWF initial perturbation along delta, as % of ||delta|| (Methods): 100 |<p, delta>| / ||delta||^2.
Null 1 (as published): 200 random B^1/2 z changes over the whole perturbation region, same norm as delta.
Null 2 (envelope-matched): B-smoothed noise times the B-smoothed |delta|, per-variable norm of delta (same place and size).
Reads runs/ensicenv_<basin>_<t0>/ensic_summary.json; checks that proj and the whole-region null reproduce ensicv5_*."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2] / "results/hpc/runs"
rows = []
for lead, t0 in [(0.75, "20210713T12"), (2.75, "20210711T12")]:
    for b in ["alz", "ahr", "vesdre"]:
        n = json.load(open(R / f"ensicenv_{b}_{t0}/ensic_summary.json")); o = json.load(open(R / f"ensicv5_{b}_{t0}/ensic_summary.json"))
        dn = n["incr_norm"]; pc = lambda x: 100 * np.median(np.abs(np.asarray(x))) / dn ** 2
        same = np.allclose(n["proj"], o["proj"], rtol=1e-4) and np.allclose(n["proj_random"], o["proj_random"], rtol=1e-4)
        rows.append((lead, b, pc(n["proj"]), pc(n["proj_random"]), pc(n["proj_random_envelope"]), pc(o["proj"]), pc(o["proj_random"]), same))
        print(f"{lead:4.2f} {b:7s} real {rows[-1][2]:5.1f}%  whole-region null {rows[-1][3]:5.1f}%  envelope null {rows[-1][4]:5.1f}%"
              f"  | published real {rows[-1][5]:5.1f}% null {rows[-1][6]:5.1f}%  reproduced={same}")
for lead in (0.75, 2.75):
    r = [x for x in rows if x[0] == lead]
    print(f"{lead}: real {min(x[2] for x in r):.0f}-{max(x[2] for x in r):.0f}%, whole-region {min(x[3] for x in r):.0f}-{max(x[3] for x in r):.0f}%, "
          f"envelope {min(x[4] for x in r):.0f}-{max(x[4] for x in r):.0f}%")
