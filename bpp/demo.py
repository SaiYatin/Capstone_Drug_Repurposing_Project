"""
Live demo: rank all drugs for one held-out disease and explain one drug, in a readable form.

  python -m bpp.demo --run demo/main_s0 --disease "Myasthenia Gravis" --explain Pyridostigmine

Uses exactly the same model code as training and evaluation (bpp.train.Runner + bpp.explain.explain_query);
it only prints the result for one disease instead of writing files. The disease must be held out from training
(one of the 6 rare targets, or a validation disease), so the ranking is a genuine zero-shot prediction.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bpp.explain import clean, explain_query
from bpp.train import Runner, build_parser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="demo/main_s0", help="folder with best.pt + results.json")
    ap.add_argument("--data", default="datasets/bpp_primekg")
    ap.add_argument("--disease", default="Myasthenia Gravis", help="a rare target, or (part of) a validation disease name")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--explain", default="", help="drug to explain, e.g. Pyridostigmine (optional)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()

    run = Path(a.run)
    saved = json.loads((run / "results.json").read_text())["args"]
    args = build_parser().parse_args(["--data", a.data, "--out", str(run / "_demo_tmp"), "--split", saved["split"],
                                      "--device", a.device, "--seed", str(saved["seed"]),
                                      "--dim", str(saved["dim"]), "--layers", str(saved["layers"]),
                                      "--loss", saved["loss"], "--relations", saved["relations"]]
                                     + (["--prior"] if saved["prior"] else []))
    r = Runner(args)
    ck = torch.load(run / "best.pt", map_location=r.dev, weights_only=False)
    r.model.load_state_dict(ck["model"])
    r.model.eval()

    # the query disease: a rare target (its primary node) or a held-out validation disease
    targets = {n.lower(): (n, int(p), True) for n, p in r.task.split["target_primary"].items()}
    q = a.disease.lower()
    if q in targets:
        label, d, offl = targets[q]
    else:
        hits = [v for v in r.task.valid if q in clean(r.kg.node_names[v]).lower()]
        if not hits:
            raise SystemExit(f"'{a.disease}' is neither a rare target ({', '.join(t for t, _, _ in targets.values())}) "
                             "nor a validation disease; only held-out diseases give a genuine zero-shot demo.")
        d, offl = hits[0], False
        label = clean(r.kg.node_names[d])
    known = set(r.task.eval_labels(d, offl).tolist())

    with torch.no_grad():
        sc = r.forward([d], train=False)[0].float().cpu().numpy()
    order = np.argsort(-sc)
    print(f"\n{label}: drug links hidden during training; ranking all {len(sc):,} drugs "
          f"(model {run.name}, best epoch {ck['epoch']})\n")
    print(f"{'Rank':>4}  {'Drug':32s} {'Score':>7}  In PrimeKG for this disease?")
    for k, c in enumerate(order[:a.top], 1):
        print(f"{k:>4}  {clean(r.kg.node_names[r.task.drugs[c]]):32s} {sc[c]:7.2f}  {'yes (known drug)' if c in known else 'no (candidate)'}")
    found = sorted(int(np.flatnonzero(order == c)[0]) + 1 for c in known)
    print(f"\nKnown drugs of this disease are at ranks {found} of {len(sc):,}.")

    if a.explain:
        col = next((i for i, g in enumerate(r.task.drugs) if clean(r.kg.node_names[g]).lower() == a.explain.lower()), None)
        if col is None:
            raise SystemExit(f"drug '{a.explain}' not found")
        e = explain_query(r, d, col)
        rank = int(np.flatnonzero(order == col)[0]) + 1
        print(f"\nWhy {e['drug']} (rank {rank})?  score = path {e['path_logit']:.2f} + prior "
              f"{e['prior_logit']:.2f}" if e["prior_logit"] is not None else f"\nWhy {e['drug']} (rank {rank})?")
        for k, p in enumerate(e["paths"], 1):
            print(f"  path {k}: {p['text']}")
    print(f"\n[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
