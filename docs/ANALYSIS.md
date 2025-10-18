# Electro_situation technical assessment and improvement plan

This document provides a static analysis of the Python scripts in this repository and an actionable plan to improve performance, portability, maintainability, and developer experience.

## Project overview

Standalone Python scripts generate an electromagnetic “situation” heatmap over a small WGS‑84 lat/lon rectangle near Ruili. The workflow:
- date.py builds a lat/lon grid, computes a distance–weighted kernel contribution from a set of sample points, normalizes the grid, and writes text files.
- google-map-date.py transforms the normalized grid into Google Maps Heatmap Layer entries.
- plot.py renders the grid to a PNG with transparency using matplotlib.
- test.py is a loop/perf stub.

No packaging, tests, or CLI exist. I/O paths are hard‑coded to absolute Windows drive letters, making the code non‑portable.

## File-by-file summary

- python/date.py
  - Purpose: Core computation. Builds an N×N grid between two given lat/lon corners, computes a kernel-weighted influence from 10 hard-coded points using a Haversine distance, normalizes the matrix by its maximum, and writes web_lat.txt, web_lon.txt, and Rs.txt to disk.
  - Key functions:
    - get_distanc(lat1, lon1, lat2, lon2): Haversine distance in meters. Decorated with numba.jit.
    - DKE(h, d, omega_post): Positive kernel, nonzero if d < h. Quartic/Epanechnikov-like: (3/π)·(1/h²)·ω·(1 − (d/h)²)².
    - DKE_negative(h, d, omega_negative): Unused alternate kernel form.
    - Normalize(data, max): Element/max. Used in a Python double loop.
  - Hard-coded parameters: N=1300; bounding box corners; h=1500 m; 10 test points with weights.
  - Outputs: E:\课题\result\web_lat.txt, web_lon.txt, Rs.txt (absolute Windows paths).
  - Performance: Triple nested Python loops over i, j, and points; only the distance function is numba-jitted.

- python/google-map-date.py
  - Purpose: Convert grid into Google Maps Heatmap Layer entries.
  - Behavior: Loads Rs.txt, web_lat.txt, web_lon.txt; writes lines like {location:new google.maps.LatLng(lat,lon),weight:val}, to gis-1.txt.
  - I/O: All absolute Windows paths under E:\课题\python\.
  - Notes: Opens output with a+ (append), which can silently duplicate entries across runs.

- python/plot.py
  - Purpose: Render the normalized grid to a PNG using a custom alpha-varying rainbow colormap.
  - I/O: Reads Rs.txt and writes Result.png to E:\课题\result\.
  - Notes: Uses very high DPI (1000) and disables axes to produce a transparent overlay.

- python/test.py
  - Purpose: Micro-benchmark stub with nested loops; does not run the real algorithm.

## Data flow and parameterization points

ASCII data flow:

  [date.py]
      ├─ inputs (in-code constants):
      │   • N (grid size)
      │   • Bounding box (web_begin_lat/lon, web_end_lat/lon)
      │   • Kernel radius h (meters)
      │   • Points: [(lat, lon, weight), …]
      ├─ compute grid (web_lat[N], web_lon[N])
      ├─ compute Rs[N×N] via kernel accumulation
      ├─ normalize Rs by max
      └─ outputs (text):
          • web_lat.txt
          • web_lon.txt
          • Rs.txt

  [google-map-date.py]
      ├─ inputs: web_lat.txt, web_lon.txt, Rs.txt
      └─ output: gis-1.txt with HeatmapLayer entries

  [plot.py]
      ├─ input: Rs.txt
      └─ output: Result.png heatmap image

Parameterization points to externalize via CLI/config:
- Grid: N, bounding box corners (or center + size), indexing order.
- Kernel: radius h, kernel type (positive/cost), weight scaling, optional thresholding.
- Points: CSV/JSON file path, column names, units.
- I/O: output directory, file formats (txt, npy/npz, png), overwrite/append policy.
- Rendering/export: colormap, image size/DPI, Google Maps thresholds and value scaling.

## Hard-coded Windows paths and assumptions

Found absolute paths that break on non-Windows systems and on machines without an E: drive. Exact occurrences:

- python/date.py
  - Lines 73–76, 118–119:
    - e:/课题/result/web_lat.txt
    - e:/课题/result/web_lon.txt
    - e:/课题/result/Rs.txt

- python/google-map-date.py
  - Lines 3–6:
    - e:/课题/python/Rs.txt
    - e:/课题/python/web_lat.txt
    - e:/课题/python/web_lon.txt
    - e:/课题/python/gis-1.txt

- python/plot.py
  - Lines 9, 26:
    - e:/课题/result/Rs.txt
    - e:/课题/result/Result.png

Assumptions/risks:
- Windows drive letter E: and a Chinese folder name (课题) are assumed to exist.
- Forward slashes are used; they happen to work on Windows but are still absolute and non-portable.
- Scripts write to absolute paths without ensuring directories exist.
- Encoding/locale for non-ASCII path segments is not considered.

Proposed cross-platform replacement pattern using pathlib + argparse:

- Add an --out-dir argument with a default like ./outputs and ensure it exists:

  from pathlib import Path
  import argparse

  parser = argparse.ArgumentParser()
  parser.add_argument('--out-dir', type=Path, default=Path('outputs'))
  args = parser.parse_args()
  out_dir = args.out_dir.expanduser().resolve()
  out_dir.mkdir(parents=True, exist_ok=True)

  (out_dir / 'web_lat.txt').write_text('...')  # or np.savetxt(out_dir / 'web_lat.txt', web_lat)

- Similarly, allow --in-dir or explicit file arguments for reading previously produced artifacts.
- Prefer relative paths under repo (outputs/, data/) rather than absolute system paths.

## Performance assessment

Hotspots and observations:
- The dominant cost is the triple nested Python loop in date.py over i, j, and points. While get_distanc is JIT-compiled, the outer loops are not and incur Python overhead for ~1.7M grid cells × 10 points ≈ 16.9M distance evaluations.
- Normalization uses explicit loops instead of vectorized NumPy operations.
- Some redundant work can be avoided by restricting computation to neighborhoods within radius h around each point.

Actionable improvements with rough impact:
- Move the entire accumulation into a single Numba nopython kernel with parallel loops (prange) and fastmath. Estimated 5–20× speedup vs CPython loops, depending on CPU and N value.

  @numba.njit(parallel=True, fastmath=True, cache=True)
  def accumulate_rs(web_lat, web_lon, dots_lat, dots_lon, dots_w, h):
      N = web_lat.size
      rs = np.zeros((N, N), dtype=np.float32)
      for i in numba.prange(N):
          for j in range(N):
              s = 0.0
              for k in range(dots_lat.size):
                  d = haversine_m(web_lat[i], web_lon[j], dots_lat[k], dots_lon[k])
                  if d < h:
                      r = d / h
                      s += (3.0 / math.pi) * dots_w[k] * (1.0 - r*r)**2 / (h*h)
              rs[i, j] = s
      return rs

- Vectorize normalization: Rs /= Rs.max() if max > 0. Eliminates two Python loops. ~100× faster for this step.
- Restrict computation to neighborhoods: For each dot, compute the index window that falls within roughly ±h in degrees and only evaluate distances within that window. With h=1.5 km and a ~6×9 km grid, this prunes a large fraction of grid cells (~30–70% depending on overlap). 2–4× end-to-end improvement on top of Numba.
- Precompute grid lat/lon in radians and constant cos(lat) terms to reduce repeated trig work inside loops. 1.2–1.5×.
- Optional: Use broadcasting over an (N×N) grid one dot at a time to accumulate contributions in pure NumPy. Memory footprint grows but can be efficient if processed per-point to keep peak usage moderate. Comparable to Numba when well-structured.
- I/O: Prefer np.save/np.load (binary) over text for speed and fidelity; use gzip if needed. 10–50× faster load/save than text for large grids.

Numeric robustness:
- Normalization divides by max without checking for zero. Guard with max <= 0 → return zeros.
- Earth radius uses R=6373.0 km; standard mean Earth radius is 6371.0 km. Consider adopting a canonical value.
- Data type: Rs can be float32 to halve memory and improve cache behavior with negligible visual impact.

## Portability and structure

- Paths: Replace absolute Windows paths with pathlib-driven paths and make outputs configurable via CLI. Ensure directories exist.
- OS assumptions: Avoid drive letters; support Unicode paths by relying on pathlib and not mixing manual string concatenation.
- Repository structure: Convert scripts into a package with a CLI entry point and modular code to enable testing and reuse.

Proposed package layout:

  electro_situation/
    __init__.py
    cli.py                 # argparse or Typer entry points
    grid.py                # grid construction utilities
    kernels.py             # DKE and related kernels
    haversine.py           # distance utilities (Numba-capable)
    compute.py             # orchestration of the pipeline
    exporters/
      google_maps.py       # emit HeatmapLayer JSON/JS
    viz/
      plotting.py          # matplotlib plotting
  tests/
    test_haversine.py
    test_kernels.py
    test_compute.py
  data/                    # sample points CSV (optional)
  outputs/                 # default output dir (gitignored)

- CLI examples:
  - electro-situation compute --bbox "24.038639,97.835673,23.985706,97.921106" --grid-size 1300 --radius-m 1500 --points points.csv --out-dir outputs
  - electro-situation export-google --in-dir outputs --out outputs/gis-1.txt --threshold 0.05
  - electro-situation plot --in-dir outputs --out outputs/Result.png --cmap rainbow_alpha --dpi 300

## Dependencies and environment

Observed imports:
- numpy
- numba
- matplotlib (for plotting)
- time, math, os (stdlib)

Python version: not declared. Numba compatibility constraints typically drive the supported versions. Suggested baseline: Python 3.9–3.11 with a Numba version that supports your chosen Python.

Draft requirements.txt (added at repo root):
- numpy
- numba
- matplotlib

Pin exact versions as needed for deployment consistency (e.g., numpy~=1.26, numba~=0.59, matplotlib~=3.8) after testing on your target Python version.

## Risks and bugs discovered

- Non-portable absolute Windows paths; directories may not exist; Unicode path concerns.
- Performance: Triple Python loops dominate; Numba only wraps the distance function; normalization is non-vectorized.
- Potential divide-by-zero on normalization when all Rs elements are zero.
- google-map-date.py appends to gis-1.txt causing duplicate entries across runs; lacks thresholding which can bloat files (N≈1300² ≈ 1.7M potential entries).
- plot.py writes extremely high-DPI images; file sizes can be very large without clear benefit.
- No input validation (e.g., bounds on N, h, lat/lon range).
- No tests; no reproducible environment; no packaging/CLI.

## Recommended backlog

Quick wins (S = small, M = medium, L = large; P1 highest priority):
- P1 M: Replace absolute paths with pathlib + argparse; add --out-dir and create directories automatically. Default to ./outputs. Update all scripts. (Cross-platform usability)
- P1 M: Vectorize normalization and guard divide-by-zero. (Correctness + speed)
- P2 S: Switch text outputs to npy/npz for Rs, keep optional txt export. (I/O speed + precision)
- P2 S: Change google-map-date.py to open output with 'w' not 'a+' and add a minimum weight threshold to reduce noise/size. (Usability)
- P2 S: Add __main__ guards and logging; remove unused with open blocks. (Hygiene)
- P2 S: Use R=6371.0 km for haversine and precompute radians for grid. (Accuracy + micro perf)

Larger tasks:
- P1 L: Refactor into a package with a CLI (argparse or Typer), modules for grid/kernels/compute/exporters, and an installable entry point. (Maintainability, testability)
- P1 M: Move accumulation into a Numba nopython parallel kernel or a per-point NumPy broadcast loop; add optional neighborhood pruning. (5–20× speedup)
- P2 M: Implement CSV/JSON input for points with lat/lon/weight schema and validation. (Flexibility)
- P2 M: Add unit tests (pytest) for haversine, kernel, normalization, and a small end-to-end sample. (Reliability)
- P2 S: Provide Folium-based HTML heatmap exporter as an alternative to manual JS. (DX)
- P3 S: Provide Dockerfile or conda environment for reproducible runs. (Portability)
- P3 S: Add CI to run tests and linting. (Quality)

Rough impact estimates:
- Numba-parallel or broadcast compute: 5–20× speedup for N=1300 and ~10 points.
- Neighborhood pruning: additional 2–4× depending on overlap and h.
- Vectorized normalization: negligible in total but removes O(N²) Python loops.
- Binary I/O: 10–50× faster load/save vs text.

## Next steps

1) Adopt requirements.txt in this repo and test on a target Python (3.10 or 3.11). Pin versions post-validation.
2) Remove absolute paths and parameterize I/O using pathlib + argparse; default to ./outputs.
3) Improve compute performance via a Numba-parallel kernel and vectorized normalization.
4) Introduce a CSV input for points and a minimal CLI for compute, export, and plot.
5) Add unit tests for core math and a small 50×50 grid smoke test.
6) Consider refactoring into the proposed package layout with a CLI entry point.
