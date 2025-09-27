# Assignment 2 — Timing Attack on AES in Software (Ready Package)

This package contains a **vectorized, streaming** solver that recovers all 16 AES key bytes from timing traces
and generates all deliverables required by the assignment.

## Contents
- `solve_assignment2.py` — main, **well‑commented** solver (NumPy‑vectorized; no loops over key guesses).
- `run_assignment2.py` — convenience runner wired to `Timing_Noisy.csv`.
- `requirements.txt` — minimal dependencies.

> **No provided data are included.** Per the assignment policy, this package does **not** ship any trace files
> or other provided data. You will run it locally with your copy of the CSV.

## How to Run
```bash
pip install -r requirements.txt

# Example (adjust --csv if your file lives elsewhere)
python solve_assignment2.py   --csv Timing_Noisy.csv   --outdir assignment2_outputs   --lastname OmidiZadeh
```
Outputs will be created in `--outdir`:
- `key.txt` — recovered AES key (hex + decimal).
- `plots_k_t/*.png` — 16 figures: t‑value vs 256 key guesses per byte.
- `plots_nrtraces_t/*.png` — 16 figures: t‑value vs number of traces for all guesses (correct guess emphasized).
- `nrtraces_explanation.txt` — 2‑sentence summary + minimal traces per byte.
- `README.txt` — auto‑generated summary of the above.
- `<lastname>_Assignment2.zip` — archive of all deliverables.

## Compliance with the Instructor’s 4 Points
1. **No simple loops:** Implementation is **NumPy‑vectorized** (binning via `np.bincount`, projection to key guesses via a precomputed 256×256 decision matrix and a single matrix multiply). Only a small loop over **16 bytes** remains (negligible).
2. **Generate everything:** The script creates **all required plots**, **key file**, a **short explanation**, and wraps them into a **ZIP**. Source is **well‑commented**.
3. **README included:** Besides the auto‑generated `README.txt` in outputs, this package ships this `README.md`. If a task could not be solved (e.g., a byte never crosses the threshold), `README.txt` and console notes explain likely reasons and remedies.
4. **Do not re‑upload provided data:** This package includes **no data**. It only produces figures and text files; it does **not** reship traces or any dataset.

## Notes / Troubleshooting
- If some bytes do not cross the |t| threshold: use more traces, try `--bit 6` or `--bit 5`, or verify CSV integrity (1e6 rows, 17 columns).
- The solver streams the CSV in chunks (`--step`), so memory stays modest.
- You can adjust the threshold (`--thr`, default 4.5) and step size (`--step`, default 10000).


