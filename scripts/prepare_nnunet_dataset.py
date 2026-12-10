#!/usr/bin/env python3
"""BiElast-CTS -> nnU-Net v2 raw dataset (Dataset501_BiElastCTS).

Bemenet : Final/{Control,CTS}/<n> B-mode.bmp, <n> Mask.bmp, Final/Fetures.xlsx
Kimenet : nnUNet_raw/Dataset501_BiElastCTS/
            imagesTr, labelsTr   (120 eset, 5-fold keresztvalidacio)
            imagesTs, labelsTs   (27 eset, erintetlen teszt)
            dataset.json, splits_final.json, cases.csv

Futtatas a BiElast-CTS mappa gyokerebol:  python3 scripts/prepare_nnunet_dataset.py
Csak numpy, pandas, openpyxl, Pillow kell hozza. Fix seed -> mindig ugyanaz a felosztas.
"""
import json, os, random, sys
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from PIL import Image

SEED = 20261210
N_TEST = 27
N_FOLDS = 5
DATASET = "Dataset501_BiElastCTS"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "Final")
OUT = os.path.join(ROOT, "nnUNet_raw", DATASET)
PREFIX = {"Control": "ctrl", "CTS": "cts"}


def largest_component(m):
    """A legnagyobb osszefuggo folt megtartasa (4-szomszedsag); visszaadja az eldobott pixelek szamat is."""
    m = m.copy(); H, W = m.shape
    lab = np.zeros((H, W), np.int32); sizes = {}; n = 0
    for y in range(H):
        for x in range(W):
            if m[y, x] and not lab[y, x]:
                n += 1; q = deque([(y, x)]); lab[y, x] = n; c = 0
                while q:
                    a, b = q.popleft(); c += 1
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        u, v = a + da, b + db
                        if 0 <= u < H and 0 <= v < W and m[u, v] and not lab[u, v]:
                            lab[u, v] = n; q.append((u, v))
                sizes[n] = c
    if n <= 1:
        return m, 0
    keep = max(sizes, key=sizes.get)
    return lab == keep, int(sum(s for k, s in sizes.items() if k != keep))


def main():
    rng = random.Random(SEED)
    df = pd.read_excel(os.path.join(SRC, "Fetures.xlsx"))
    df.columns = [c.strip() for c in df.columns]
    rows = []
    for _, r in df.iterrows():
        g, i = r["Group"], int(r["Image Number"])
        b = Image.open(os.path.join(SRC, g, f"{i} B-mode.bmp"))
        m = Image.open(os.path.join(SRC, g, f"{i} Mask.bmp"))
        assert b.mode == "L" and m.mode == "L" and b.size == m.size, (g, i)
        rows.append(dict(case=f"{PREFIX[g]}_{i:03d}", group=g, number=i, ncs=int(r["NCS"]),
                         csa=float(r["CSA"]), swe_mean=float(r["SWE_mean"]),
                         pattern=r["Pattern"], echogenicity=r["Echogenicity"],
                         width=b.size[0], height=b.size[1]))
    cases = pd.DataFrame(rows).sort_values(["group", "number"]).reset_index(drop=True)

    # Gyanithatoan osszetartozo felvetelek: egymast koveto sorszam + pontosan azonos kepmeret.
    # (Nincs betegazonosito; ez csak ovatossagi heurisztika, hogy ne keruljenek kulon foldba.)
    cl, cid, prev = [], -1, None
    for _, r in cases.iterrows():
        key = (r.group, r.width, r.height)
        if prev is None or key != prev[0] or r.number != prev[1] + 1:
            cid += 1
        cl.append(cid); prev = (key, r.number)
    cases["cluster"] = cl

    clusters = defaultdict(list)
    for _, r in cases.iterrows():
        clusters[r.cluster].append(r.case)
    stratum_of = {c: (cases[cases.cluster == c].iloc[0].group, int(cases[cases.cluster == c].iloc[0].ncs)) for c in clusters}
    by_stratum = defaultdict(list)
    for c, s in stratum_of.items():
        by_stratum[s].append(c)

    # --- teszt: retegzett (csoport x NCS), klasztereket nem bontja meg
    n_all = len(cases); test_clusters = set(); quota = {}
    for s, cs in by_stratum.items():
        quota[s] = N_TEST * sum(len(clusters[c]) for c in cs) / n_all
    target = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: quota[s] - int(quota[s]), reverse=True)[: N_TEST - sum(target.values())]:
        target[s] += 1
    for s in sorted(by_stratum):
        cs = sorted(by_stratum[s]); rng.shuffle(cs); got = 0
        for c in cs:
            if got + len(clusters[c]) <= target[s]:
                test_clusters.add(c); got += len(clusters[c])
    cases["split"] = ["test" if c in test_clusters else "train" for c in cases.cluster]

    # --- 5 fold a tanito reszen: retegzett, klaszter-tarto
    fold_of = {}; fold_tot = [0] * N_FOLDS
    for s in sorted(by_stratum):
        cs = [c for c in sorted(by_stratum[s]) if c not in test_clusters]
        rng.shuffle(cs); cs.sort(key=lambda c: -len(clusters[c]))
        cnt = [0] * N_FOLDS
        for c in cs:
            f = min(range(N_FOLDS), key=lambda k: (cnt[k], fold_tot[k], k))
            fold_of[c] = f; cnt[f] += len(clusters[c]); fold_tot[f] += len(clusters[c])
    cases["fold"] = [fold_of.get(c, -1) for c in cases.cluster]

    # --- fajlok irasa
    for d in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    px, dropped = [], []
    for _, r in cases.iterrows():
        b = Image.open(os.path.join(SRC, r.group, f"{r.number} B-mode.bmp"))
        m = np.asarray(Image.open(os.path.join(SRC, r.group, f"{r.number} Mask.bmp"))) > 127
        m, d = largest_component(m)
        sfx = "Tr" if r.split == "train" else "Ts"
        b.save(os.path.join(OUT, f"images{sfx}", f"{r.case}_0000.png"))
        Image.fromarray(m.astype(np.uint8), mode="L").save(os.path.join(OUT, f"labels{sfx}", f"{r.case}.png"))
        px.append(int(m.sum())); dropped.append(d)
    cases["mask_px"] = px
    cases["mask_px_dropped"] = dropped
    cases["mm2_per_px_from_csa"] = (cases.csa / cases.mask_px).round(6)

    train = cases[cases.split == "train"]
    json.dump({"channel_names": {"0": "B-mode"},
               "labels": {"background": 0, "median_nerve": 1},
               "numTraining": int(len(train)), "file_ending": ".png",
               "name": "BiElastCTS", "reference": "https://doi.org/10.5281/zenodo.20271226",
               "licence": "CC BY 4.0",
               "description": "B-mode wrist ultrasound, median nerve mask (BiElast-CTS). 120 train (5-fold) + 27 held-out test."},
              open(os.path.join(OUT, "dataset.json"), "w"), indent=2)
    splits = [{"train": sorted(train[train.fold != f].case), "val": sorted(train[train.fold == f].case)} for f in range(N_FOLDS)]
    json.dump(splits, open(os.path.join(OUT, "splits_final.json"), "w"), indent=2)
    cases.to_csv(os.path.join(OUT, "cases.csv"), index=False)
    print("kesz:", OUT, "| train", len(train), "| test", int((cases.split == "test").sum()), "| klaszter", len(clusters))


if __name__ == "__main__":
    sys.exit(main())
