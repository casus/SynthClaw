# Granular Realism Metric Validation (`experiments/realism_metric_validation/`)

This experiment addresses the reviewer question:
> *"The authors select realism metrics based on three manually defined realism levels. Is this sufficient to justify the metric selection?"*

## Experimental Design

To test metric sensitivity and monotonicity beyond the three coarse levels of our custom dataset, we construct a **5-level granular realism ladder** (`L5: Very High` → `L1: Very Low`) on the independent public **OE Benchmark** scene (`experiments/benchmarks/oe_benchmark/assets/oe_logo_demo.blend`) using SynthClaw (`BLENDER_EEVEE`, `640×360`, `32` renders/level, identical scene randomization `seed = 3001`):

| Level | Rank | Physical Realism Configuration |
|---|---|---|
| **Very High (L5)** | 5 | Agent-calibrated tabletop & logo parameters (median LLM config from OE benchmark) |
| **High (L4)** | 4 | 67% linear interpolation from default (`L2`) toward agent-calibrated (`L5`) |
| **Medium (L3)** | 3 | 33% linear interpolation from default (`L2`) toward agent-calibrated (`L5`) |
| **Low (L2)** | 2 | Original uncalibrated `oe_logo_demo.blend` default parameters |
| **Very Low (L1)** | 1 | Smooth, glossy, untextured plastic CGI appearance (within valid brightness bounds) |

### Exact Parameter Changes Across Realism Levels

All scene geometry, object placement, camera intrinsics/extrinsics, lighting, render engine (`BLENDER_EEVEE`), randomization `seed = 3001`, and ground-truth binary masks (`OE_Mask` AOV) are held **strictly identical** across all 5 levels. Only the **7 exposed material `ShaderNodeValue` nodes** across the tabletop (`Material.001`) and 3D-printed OE logos (`Material.002`) are varied:

| Level | `Table_Brightness` | `Table_Contrast` | `Table_Roughness` | `Table_Grain_Strength` | `Logo_Roughness` | `Logo_Bump_Strength` | `Logo_Color_Mix` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Very High (L5)** | `+0.080` | `+0.150` | `0.400` | `0.080` | `0.420` | `0.080` | `0.150` |
| **High (L4)** | `+0.053` | `+0.100` | `0.430` | `0.053` | `0.460` | `0.053` | `0.114` |
| **Medium (L3)** | `+0.027` | `+0.050` | `0.470` | `0.027` | `0.500` | `0.027` | `0.078` |
| **Low (L2, Default)** | `0.000` | `0.000` | `0.500` | `0.000` | `0.545` | `0.000` | `0.042` |
| **Very Low (L1)** | `-0.060` | `-0.150` | `0.120` | `0.000` | `0.150` | `0.000` | `0.000` |

**Physical effect of each parameter group:**
- **Tabletop surface (`Material.001`):**
  - `Table_Brightness` & `Table_Contrast` (`ShaderNodeBrightContrast` on `background_texture_1.png`): shifts the tabletop from dim, flat low-contrast CGI (`-0.06 / -0.15` at `L1`) toward the brighter, crisper real tabletop photographs (`+0.08 / +0.15` at `L5`).
  - `Table_Roughness` (`Principled BSDF.Roughness`): transitions from mirror-like glossy plastic (`0.12` at `L1`) to realistic semi-matte tabletop reflectance (`0.40–0.50` at `L2–L5`).
  - `Table_Grain_Strength` (`ShaderNodeTexNoise` scale 40 → `ShaderNodeBump` → `Principled BSDF.Normal`): introduces fine physical micro-grain across the tabletop (`0.00` completely smooth at `L1–L2` up to `0.08` at `L5`).
- **3D-printed OE logos (`Material.002`):**
  - `Logo_Roughness` (`Principled BSDF.Roughness`): moves from overly glossy synthetic plastic (`0.15` at `L1`) to realistic matte/satin 3D-printed filament (`0.42–0.545` at `L2–L5`).
  - `Logo_Bump_Strength` (`Noise Texture` → `ShaderNodeBump` → `Principled BSDF.Normal`): adds 3D-printing surface micro-irregularity (`0.00` smooth CGI at `L1–L2` up to `0.08` at `L5`).
  - `Logo_Color_Mix` (`Mix Shader.001.Factor`): blends subtle procedural tonal variation into the uniform dark base shader (`0.00` flat solid color at `L1` up to `0.15` at `L5`).

All 7 metrics from Table `tab:metrics-realism` (`MSE`, `NRMSE`, `SSIM`, `PSNR`, `LPIPS`, $dN_f$, and `FID`) are computed against the `43` in-domain real OE photographs (`Real/train`, white tabletop), together with signed Spearman rank correlations ($\rho$, where `+1.00` indicates perfect monotonic agreement with increasing realism). To match the custom dataset protocol, **FID is computed using 3×2 patch splitting with 15% overlap** (`258` real patches vs. `192` synthetic patches per level), keeping the real Gaussian distribution fixed across all 5 levels.

## Key Findings for Reviewer Rebuttal

1. **Cross-dataset consistency uniquely validates $dN_f$ and patch-based FID:**
   - On the **Custom dataset (3 levels)**, pixel-wise metrics (`MSE`, `NRMSE`, `SSIM`, `PSNR`) misranked `Medium` ahead of `High`, leaving `LPIPS`, $dN_f$, and `FID`.
   - On the **granular OE Benchmark (5 levels, unpaired)**, **$dN_f$ ($\rho = +1.00$, `0.021 → 0.770`) and patch-based FID ($\rho = +1.00$, `182.43 → 194.03`)** are the **only** two metrics that achieve perfect monotonic ranking and select the highest-realism level across *both* datasets.
2. **Why `SSIM` and unpaired `LPIPS` fall short:**
   - **SSIM ($\rho = +0.30$):** Misranks `Medium` (`0.7761`) above `Very High` (`0.7733`) on OE, replicating its failure on the custom dataset.
   - **LPIPS ($\rho = +0.90$):** Compressed to a 1.8% band (`0.609–0.620`) on unpaired images and slightly reverses `L5` vs. `L4` (`0.610` vs. `0.609`).
3. **Why $dN_f$ is preferred for iterative optimization alongside FID/KID for final evaluation:**
   - Both $dN_f$ and patch-based FID track realism monotonically ($\rho = +1.00$), while $dN_f$ offers a **36× dynamic range** (`0.021` to `0.770`) even on tiny 4-image probe batches without requiring patch-grid covariance estimation.

## Output Files

- `results/extended_table.tex` — Ready-to-paste extended LaTeX table (`\usepackage{multirow}` required).
- `results/metrics.json` & `results/metrics.csv` — Full numerical results and Spearman correlations.
- `results/realism_monotonicity.svg` — 2-panel Arial pastel vector figure (normalized metric curves + Spearman $\rho$ comparison).
- `results/oe_realism_levels_gallery.svg` — Horizontal 5-panel (`L1 → L5`) native `1920×1080` render gallery where ~65% of each column is a zoomed-in `509×509` px inset of the OE letters.

## Reproducing

```bash
python3 experiments/realism_metric_validation/run_realism_validation.py --num-images 32 --seed 3001
```
