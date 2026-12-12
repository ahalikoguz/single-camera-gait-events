"""Train T2 or T2-G from training sequences (see gaitevents.train and the README).

    python scripts/train_t2.py units --real real_sequences/ --virtual virtual_sequences/ --out units.csv
    python scripts/train_t2.py bank --units units.csv --out bank_t2                       # seed 20261128
    python scripts/train_t2.py fit --units units.csv --bank bank_t2 --model T2 --out weights_new

T2-G: build the unit table with the additional virtual sequences, write a second bank of the new sets
(--sets fukuchi,schreiber,vancriekinge --views front,rear --seed 20261129 --out bank_new) and run
fit --model T2-G --bank bank_t2,bank_new. The recipe is read from configs/t2.json. One seed takes about 7 minutes
on four CPU threads once the bank exists.
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gaitevents import train  # noqa: E402


def files(arg):
    if not arg:
        return []
    if os.path.isdir(arg):
        return sorted(glob.glob(os.path.join(arg, "**", "*.npz"), recursive=True))
    with open(arg, encoding="utf-8") as f:
        return [x.strip() for x in f if x.strip()]


def read_units(path):
    return pd.read_csv(path, dtype={"person": str, "person_key": str, "trial": str, "camera": str, "file": str})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("units")
    u.add_argument("--real", required=True, help="folder or text file listing sequence npz files")
    u.add_argument("--virtual", default="")
    u.add_argument("--out", required=True)
    b = sub.add_parser("bank")
    b.add_argument("--units", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=20261128)
    b.add_argument("--sets", default="", help="restrict to these sets, e.g. fukuchi,schreiber,vancriekinge")
    b.add_argument("--views", default="", help="restrict to these views, e.g. front,rear")
    b.add_argument("--workers", type=int, default=4)
    f = sub.add_parser("fit")
    f.add_argument("--units", required=True)
    f.add_argument("--bank", required=True, help="bank folder(s), comma separated (T2-G: T2 bank first)")
    f.add_argument("--model", default="T2", choices=("T2", "T2-G"))
    f.add_argument("--seeds", default="")
    f.add_argument("--threads", type=int, default=4)
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(os.path.join(ROOT, "configs", "t2.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    if a.cmd == "units":
        U = train.build_units(files(a.real), files(a.virtual))
        U.to_csv(a.out, index=False)
        print(f"{len(U)} units; cells: {U.groupby('cell').size().to_dict()}")
    elif a.cmd == "bank":
        U = read_units(a.units)
        mask = np.ones(len(U), bool)
        if a.sets:
            mask &= U["set"].isin(a.sets.split(",")).to_numpy()
        if a.views:
            mask &= U["view"].isin(a.views.split(",")).to_numpy()
        train.generate_bank(U, a.out, cfg["bank"]["samples_per_cell"], a.seed, mask, a.workers)
    else:
        U = read_units(a.units)
        bank = train.load_banks(a.bank.split(","))
        os.makedirs(a.out, exist_ok=True)
        for seed in ([int(s) for s in a.seeds.split(",")] if a.seeds else cfg["seeds"]):
            r = train.train(U, bank, seed, a.model, cfg["training"], a.threads)
            tag = a.model.lower().replace("-", "")
            train.save(r, os.path.join(a.out, f"{tag}_seed{seed}.pt"), a.model, seed, cfg["training"])
            pd.DataFrame(r["history"]).to_csv(os.path.join(a.out, f"{tag}_seed{seed}_history.csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
