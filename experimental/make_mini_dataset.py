#!/usr/bin/env python3
"""
Creates a small H5 mini-dataset from the full dataset for smoke testing.
Usage:
    python make_mini_dataset.py [--n-train N] [--n-val N] [--n-test N] \
        [--src PATH] [--dst PATH]
"""
import argparse
import h5py
import numpy as np

SRC_DEFAULT = "/net/projects2/fermi2526/data/nugraph3-dsi.optical.fix.renamed.gnn.h5"
DST_DEFAULT = "/net/projects2/fermi2526/data/nugraph3-mini-smoke.gnn.h5"

def make_mini(src_path, dst_path, n_train, n_val, n_test):
    print(f"Reading from: {src_path}")
    print(f"Writing to:   {dst_path}")

    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        # copy scalar metadata
        for key in ("planes", "semantic_classes", "event_classes", "gen"):
            if key in src:
                src.copy(key, dst)

        # select sample subsets
        train_all = src["samples/train"].asstr()[()]
        val_all   = src["samples/validation"].asstr()[()]
        test_all  = src["samples/test"].asstr()[()]

        train_sel = train_all[:n_train]
        val_sel   = val_all[:n_val]
        test_sel  = test_all[:n_test]

        print(f"Selecting {len(train_sel)} train / {len(val_sel)} val / {len(test_sel)} test samples")

        # write sample lists
        dst.create_dataset("samples/train",      data=train_sel.astype("S"))
        dst.create_dataset("samples/validation", data=val_sel.astype("S"))
        dst.create_dataset("samples/test",       data=test_sel.astype("S"))

        # copy datasize for train samples (needed by H5DataModule)
        if "datasize/train" in src:
            datasize_all = src["datasize/train"][()]
            dst.create_dataset("datasize/train", data=datasize_all[:n_train])

        # copy dataset entries
        all_sel = list(train_sel) + list(val_sel) + list(test_sel)
        # deduplicate in case of overlap
        seen = set()
        unique_sel = [s for s in all_sel if not (s in seen or seen.add(s))]

        for i, name in enumerate(unique_sel):
            key = f"/dataset/{name}"
            if key in src:
                if "dataset" not in dst:
                    dst.create_group("dataset")
                src.copy(src[key], dst["dataset"], name=name)
            if (i + 1) % 20 == 0:
                print(f"  Copied {i+1}/{len(unique_sel)} samples...")

        print(f"Done. Mini-dataset written to {dst_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a mini-dataset for smoke testing")
    parser.add_argument("--src", default=SRC_DEFAULT, help="Source H5 file path")
    parser.add_argument("--dst", default=DST_DEFAULT, help="Destination H5 file path")
    parser.add_argument("--n-train", type=int, default=60, help="Number of train samples")
    parser.add_argument("--n-val",   type=int, default=20, help="Number of validation samples")
    parser.add_argument("--n-test",  type=int, default=20, help="Number of test samples")
    args = parser.parse_args()
    make_mini(args.src, args.dst, args.n_train, args.n_val, args.n_test)
