#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Assignment 2 – Timing Attack on AES in Software (streaming, memory-safe)
# Generates key.txt, 32 plots, nrtraces_explanation.txt, and a ZIP.
# Uses Welch's t-test on two groups derived from bit 'bit' of SBox(pt ⊕ k).

import argparse
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import zipfile
from pathlib import Path

# ---------- AES S-box ----------
SBOX = np.array([
  0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
  0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
  0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
  0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
  0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
  0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
  0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
  0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
  0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
  0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
  0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
  0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
  0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
  0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
  0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
  0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
], dtype=np.uint8)


def precompute_decisions(bitpos:int=7)->np.ndarray:
    """Precompute D[p, k] = bit_{bitpos}( SBOX[p ^ k] ) as a 256x256 uint8 matrix.
    This lets us convert per-plaintext bins into per-key-guess group-1 stats via a single
    matrix multiply with np.dot/"@" (vectorized across all guesses).
    """
    k = np.arange(256, dtype=np.uint16)
    D = np.empty((256, 256), dtype=np.uint8)
    for p in range(256):
        D[p] = ((SBOX[np.bitwise_xor(p, k)] >> bitpos) & 1).astype(np.uint8)
    return D


def update_stats_for_chunk(P_chunk: np.ndarray, t: np.ndarray, D: np.ndarray,
                           counts1: np.ndarray, sums1: np.ndarray, sums2_1: np.ndarray):
    """Update streaming sufficient statistics for one chunk.
    For each byte b, we bin by plaintext value (0..255) with np.bincount to get totals per p.
    We then *project* those 256 bins into the 256 key guesses using the decision matrix D,
    effectively summing only those measurements that fall into the decision==1 group for each guess.
    This keeps the implementation O(256) per byte (vectorized), rather than O(n_guesses*n_rows).
    """
    M = t.shape[0]
    t_sum = float(t.sum())
    t2_sum = float(np.square(t).sum())

    # Precompute weights for bincount once per chunk
    w0 = np.ones_like(t, dtype=np.float64)
    w1 = t.astype(np.float64)
    w2 = np.square(t, dtype=np.float64)

    for b in range(16):
        pv = P_chunk[:, b].astype(np.int64)
        # Per-plaintext counts and sums
        c_per_p = np.bincount(pv, weights=w0, minlength=256)
        s_per_p = np.bincount(pv, weights=w1, minlength=256)
        s2_per_p = np.bincount(pv, weights=w2, minlength=256)

        # Project bins -> guesses with matrix multiply
        counts1[b] += c_per_p @ D
        sums1[b] += s_per_p @ D
        sums2_1[b] += s2_per_p @ D

    return M, t_sum, t2_sum


def compute_tvalues(counts1: np.ndarray, sums1: np.ndarray, sums2_1: np.ndarray,
                    N: int, T_sum: float, T2_sum: float) -> np.ndarray:
    counts0 = N - counts1
    sums0 = T_sum - sums1
    sums2_0 = T2_sum - sums2_1

    eps = 1e-15
    c1 = np.maximum(counts1, 1.0)
    c0 = np.maximum(counts0, 1.0)

    mean1 = sums1 / c1
    mean0 = sums0 / c0

    var1 = np.maximum(sums2_1 / c1 - mean1**2, eps)
    var0 = np.maximum(sums2_0 / c0 - mean0**2, eps)

    t = (mean1 - mean0) / np.sqrt(var1 / c1 + var0 / c0)
    return t


def main():
    ap = argparse.ArgumentParser(description="Timing Attack on AES via t-test (streamed).")
    ap.add_argument("--csv", default="Timing_Noisy.csv")
    ap.add_argument("--outdir", default="assignment2_outputs")
    ap.add_argument("--step", type=int, default=10000)
    ap.add_argument("--bit", type=int, default=7)
    ap.add_argument("--thr", type=float, default=4.5)
    ap.add_argument("--lastname", default="Bakshi")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path.resolve()}")

    outdir = Path(args.outdir)
    plots_dirA = outdir / "plots_k_t"
    plots_dirB = outdir / "plots_nrtraces_t"
    for d in (outdir, plots_dirA, plots_dirB):
        d.mkdir(parents=True, exist_ok=True)

    D = precompute_decisions(bitpos=args.bit)

    counts1 = np.zeros((16, 256), dtype=np.float64)
    sums1 = np.zeros((16, 256), dtype=np.float64)
    sums2_1 = np.zeros((16, 256), dtype=np.float64)

    N_total = 0
    T_sum = 0.0
    T2_sum = 0.0

    t_progress = [ [] for _ in range(16) ]

    names = [f"pt{i}" for i in range(16)] + ["time"]
    t0 = time.time()
    for chunk in pd.read_csv(csv_path, header=None, names=names, chunksize=args.step):
        P = chunk.iloc[:, :16].astype(np.uint8).to_numpy(copy=False)
        tvals = chunk.iloc[:, 16].astype(np.float64).to_numpy(copy=False)

        M, s1, s2 = update_stats_for_chunk(P, tvals, D, counts1, sums1, sums2_1)
        N_total += M
        T_sum += s1
        T2_sum += s2

        t_now = compute_tvalues(counts1, sums1, sums2_1, N_total, T_sum, T2_sum)
        for b in range(16):
            t_progress[b].append(t_now[b].copy())

    t_final = compute_tvalues(counts1, sums1, sums2_1, N_total, T_sum, T2_sum)
    key_guesses = np.argmax(np.abs(t_final), axis=1)
    key_hex = "".join(f"{k:02x}" for k in key_guesses)

    with open(outdir / "key.txt", "w", encoding="utf-8") as f:
        f.write("hex: " + " ".join(f"{k:02x}" for k in key_guesses) + "\n")
        f.write("dec: " + " ".join(str(int(k)) for k in key_guesses) + "\n")

    xs = np.arange(256)
    for b in range(16):
        plt.figure(figsize=(6,4), dpi=100)
        plt.plot(xs, t_final[b], linewidth=1.0)
        plt.axhline(args.thr, linewidth=1.0)
        plt.axhline(-args.thr, linewidth=1.0)
        plt.xlabel(f"key guess for byte {b}")
        plt.ylabel("t-value")
        plt.tight_layout()
        plt.savefig(plots_dirA / f"plot_k_t_{b:02d}.png")
        plt.close()

    steps = np.arange(args.step, N_total + 1, args.step)
    for b in range(16):
        arr = np.vstack(t_progress[b])
        correct = int(key_guesses[b])
        plt.figure(figsize=(16,5), dpi=100)
        for k in range(256):
            lw = 2.0 if k == correct else 0.4
            plt.plot(steps, arr[:, k], linewidth=lw)
        plt.axhline(args.thr, linewidth=1.0)
        plt.axhline(-args.thr, linewidth=1.0)
        plt.xlabel("nr of traces")
        plt.ylabel("t-value")
        plt.tight_layout()
        plt.savefig(plots_dirB / f"plot_nrtraces_t_{b:02d}.png")
        plt.close()

    with open(outdir / "nrtraces_explanation.txt", "w", encoding="utf-8") as f:
        f.write("We plot the Welch's t-value for every key guess over increasing numbers of traces.\n")
        f.write("For each byte, the correct guess separates from wrong guesses and crosses the |t| threshold.\n\n")
        f.write(f"Threshold: {args.thr}, step size: {args.step} traces, bit: {args.bit} of SBox(pt⊕k).\n\n")
        f.write("byte_index,traces_needed\n")
        for b in range(16):
            arr = np.vstack(t_progress[b])[:, int(key_guesses[b])]
            mask = np.abs(arr) >= args.thr
            traces_needed = int(steps[np.argmax(mask)]) if mask.any() else int(steps[-1])
            f.write(f"{b},{traces_needed}\n")

    readme = f\"\"\"
Assignment 2 – Timing Attack on AES in Software (Auto-generated)
===============================================================
Outputs are in: {outdir.resolve()}

Files:
- key.txt : recovered 16-byte key in hex and decimal
- plots_k_t/*.png : t-value vs all 256 key guesses per byte
- plots_nrtraces_t/*.png : t-value vs #traces for all 256 guesses (correct guess emphasized)
- nrtraces_explanation.txt : brief summary + traces needed per byte

How it works:
- We split traces into two groups using bit {args.bit} of SBox(pt ⊕ k).
- Using Welch's t-test, the correct guess shows the largest |t|.
- Progressive plots are computed in {args.step}-trace increments while streaming the CSV.
\"\"\"
    with open(outdir / "README.txt", "w", encoding="utf-8") as f:
        f.write(readme)

    zipname = f"{args.lastname}_Assignment2.zip"
    with zipfile.ZipFile(zipname, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(outdir / "key.txt", arcname="key.txt")
        z.write(outdir / "nrtraces_explanation.txt", arcname="nrtraces_explanation.txt")
        z.write(outdir / "README.txt", arcname="README.txt")
        for p in sorted((plots_dirA).glob("*.png")):
            z.write(p, arcname=f"plots_k_t/{p.name}")
        for p in sorted((plots_dirB).glob("*.png")):
            z.write(p, arcname=f"plots_nrtraces_t/{p.name}")

    elapsed = time.time() - t0
    print(f"Done. Recovered key (hex): {key_hex}")
    print("Key (bytes, decimal):", " ".join(str(int(k)) for k in key_guesses))
    print(f"Processed {N_total} traces in ~{elapsed:.1f} s (depends on hardware).")
    print(f"Outputs: {outdir.resolve()}")
    print(f"ZIP: {Path(zipname).resolve()}")

if __name__ == "__main__":
    main()
