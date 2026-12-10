# OE Benchmark Results — Experimental Settings & Artifacts

This directory stores the quantitative outputs and publication figure for the **SynthClaw OE Benchmark**, which evaluates whether metric-guided agentic optimization of procedural Blender rendering parameters improves synthetic-to-real image similarity and downstream segmentation performance.

## Files in This Directory

| File | Description |
|---|---|
| `summary.md` | Markdown summary table comparing all optimization conditions (`Default`, `Random search`, `Scripted agent`, `Agentic`). |
| `summary.csv` | Machine-readable CSV export of the main comparison table. |
| `summary.json` | Complete aggregated JSON report including metadata, confidence intervals, runtimes, costs, and representative (`median_parameters`) configs. |
| `downstream_segmentation.md` | Held-out real-image binary segmentation metrics (Dice, IoU, Precision, Recall) and paired bootstrap 95% CIs. |
| `downstream_segmentation.json` | Per-image Dice/IoU scores across all held-out real validation images and full bootstrap statistics. |
| `benchmark_figure.svg` | 4-panel vector SVG figure (Arial typography, pastel palette): A. $dN_f$, B. Dice, C. IoU, D. Runtime breakdown. |

---

## 1. Dataset & Split Protocol

- **Source dataset:** [ABC-iRobotics OE Dataset](https://huggingface.co/datasets/ABC-iRobotics/oe_dataset) (GPL-3.0; real 1920×1080 photographs of 3D-printed OE logos with RGBA instance segmentation masks).
- **Mask conversion:** Multi-color instance masks are collapsed into binary foreground masks (`1` for any OE logo pixel, `0` for background).
- **Strict data separation:**

| Split | Source | Count | Used During Optimization? | Used for Final CV Evaluation? |
|---|---|---|---|---|
| **Calibration** | `Real/train` (`real/imgs` white tabletop) | 43 | Yes (via aggregate image-quality metrics only) | No (also used for real-only U-Net sanity check) |
| **Validation** | `Real/val` (`real/imgs` white tabletop) | 10 | **No** (never exposed to agent or metrics) | **Yes** (held-out in-domain Dice/IoU test set) |

- **Fixed calibration reference statistics** (computed at `640×360` via GraNatPy on the 43 in-domain `p0` images):
  - Reference mean Naturalness ($N_r$): `2.5765 ± 0.0181`
  - Reference dataset Shannon entropy ($H_{\text{real}}$): `4.3363`
  - Reference mean brightness: `185.3` (range `[181.8, 188.9]`), contrast std: `32.7`

---

## 2. Blender Scene & Exposed Procedural Parameters

- **Base scene:** `ABC-iRobotics/OE_Logo_BAT/scenes/oe_logo_demo.blend`, ported from Blender 2.9 + BAT to **Blender 5.0.1** (`assets/oe_logo_demo.blend`).
- **Scene modifications:**
  - Replaced deprecated Blender 2.9 Geometry Nodes with native Blender 5.0 Poisson-disk instancing (`OE_Logo_Scatter`, `Distance Min = 0.055 m`, random Z rotation and 50% X-axis flip) controlled via modifier socket `Socket_1`.
  - Replaced Blender Annotation Tool (BAT) with a single-pass **Shader AOV (`OE_Mask`)** (`1.0` on `Material.002`, `0.0` on `Material.001`) routed through Blender's compositor `File Output` node (`masks/`), verified pixel-invariant to material parameter changes.
- **Controlled rendering configuration** (identical across all conditions):
  - **Engine:** `BLENDER_EEVEE`
  - **Resolution:** `640 × 360`
  - **Controlled per-frame randomizations:** GeometryNodes `Seed` (`int_range [1, 100000]`), Camera `location.z` (`uniform [0.25, 0.50]`), Camera `rotation.x` (`uniform [-14°, 14°]`), Camera `rotation.y` (`uniform [-4.5°, 4.5°]`).
  - **Fixed random seeds:** `probe_seed = 1001` (optimization probes), `final_seed = 2001` (128-image final training datasets).
- **Adjustable scene-wide material parameters (`Material.001` tabletop + `Material.002` OE logo, `configs/parameter_bounds.yaml`):**

| Parameter | Default | Allowed Range | Description |
|---|---|---|---|
| `Table_Brightness` | `0.0` | `[-0.35, 0.35]` | Brightness offset applied to the tabletop surface texture (`Material.001`). |
| `Table_Contrast` | `0.0` | `[-0.40, 0.60]` | Contrast adjustment applied to the tabletop surface texture (`Material.001`). |
| `Table_Roughness` | `0.50` | `[0.10, 0.95]` | Specular roughness of the tabletop `Principled BSDF` (`Material.001`). |
| `Table_Grain_Strength` | `0.0` | `[0.0, 0.30]` | Fine micro-surface grain bump strength on the tabletop (`Material.001`). |
| `Logo_Roughness` | `0.545` | `[0.15, 0.85]` | Surface roughness of the 3D-printed OE logo `Principled BSDF` (`Material.002`). |
| `Logo_Bump_Strength` | `0.0` | `[0.0, 0.25]` | Micro-surface bump irregularity strength on the OE logo (`Material.002`). |
| `Logo_Color_Mix` | `0.042` | `[0.0, 0.40]` | Blend factor mixing procedural color-variation noise into the OE logo shader (`Material.002`). |

---

## 3. Optimization & Agentic Configuration

- **Primary objective:** Minimize Naturalness difference $dN_f = |N_r - N_s|$ (GraNatPy, evaluated at `640×360`).
- **Secondary diagnostic:** Dataset Shannon entropy difference $dH = |H_{\text{real}} - H_{\text{synthetic}}|$.
- **Validity guards** (reject degenerate renders before scoring):
  - Non-empty rendered images and masks
  - Minimum pixel contrast std $\ge 5.0$
  - Mean brightness within calibration `[min - 60, max + 60]`
  - Mean foreground mask coverage within `[0.005, 0.50]`
- **Optimization budget:**
  - Maximum `6` candidate configurations per run (including the initial default configuration)
  - `4` probe images per candidate (`probe_seed = 1001`)
  - `10` independent repetitions for `Random search` and `Agentic` conditions (`experiment.seed = 42`, per-rep seed `42 + rep_index * 1009`)
- **Agent harness & tool isolation:**
  - Framework: **PydanticAI** (`temperature = 0.0`, `max_tool_calls = 16`, fixed system prompt in `configs/agent_prompt.md`).
  - Exposed tools (strictly 3; no shell, filesystem, or direct `bpy` access): `inspect_scene`, `evaluate_candidate`, `get_best_candidate`.
  - Transient API errors (`503`/`429`/timeout) retry up to 3 times with exponential backoff (`10s → 20s → 40s`); unrecovered runs are logged as `completed = false` and reflected in `completion_rate`.

---

## 4. Downstream Computer Vision & Independent Quality Evaluation

- **Final synthetic training datasets:** For each condition, the representative (`median`-performing successful run by $dN_f$) parameter configuration renders `128` RGB images + binary masks using identical `final_seed = 2001`.
- **Independent distribution metric:** Unbiased **Kernel Inception Distance (KID)** computed with pretrained `torchvision` InceptionV3 2048-D features (`subset_size = 43`, `n_subsets = 50`, `seed = 42`) between the 43 real calibration images and each 128-image synthetic dataset.
- **Segmentation model (`src/oe_benchmark/segmentation.py`):**
  - Architecture: 3-level lightweight `SmallUNet` (`16`, `32`, `64` feature channels; `GroupNorm(8, C)` for domain-shift stability; bilinear upsampling + `1×1` conv decoder; single-channel binary logit output initialized to foreground prior `bias = -2.7`).
  - Input resolution: `512 × 288` with random horizontal/vertical flip augmentation during training.
  - Optimization: `BCEWithLogitsLoss + Soft Dice Loss`, `Adam` (`lr = 1e-3`) with `CosineAnnealingLR`, `batch_size = 8`, `30` epochs.
  - Training repetitions: `5` fixed seeds (`[11, 22, 33, 44, 55]`).
  - Sanity check: Real-only reference model trained on the 43 `Real/train` calibration pairs and evaluated on the 10 held-out `Real/val` pairs (`Dice = 0.8664 ± 0.0120`, `IoU = 0.7647 ± 0.0187`).
- **Statistical comparison:** Image-level **paired bootstrap** (`2,000` resamples, `seed = 42`) reporting 95% confidence intervals for $\Delta\text{Dice}$ and $\Delta\text{IoU}$ across the 10 held-out real validation images.

---

## 5. Interpreting `benchmark_figure.svg`

### 5.1 Comparison Conditions & Visually Obvious Differences

`benchmark_figure.svg` compares four rendering-configuration conditions evaluated under identical scene geometry, camera poses, randomization seeds, and downstream training settings:

| Condition | Description |
|---|---|
| **Default** | Unmodified parameters from the ported `oe_logo_demo.blend` scene (no optimization). |
| **Random search** | Equal-budget baseline (initial default + 5 uniform random draws across the 7 parameters, repeated across 10 independent runs). |
| **Scripted agent** | Deterministic, hand-coded heuristic baseline written specifically for this scene's parameter names to verify the closed-loop tool interface offline without an LLM API. |
| **Agentic (`gemini-3.5-flash-lite`)** | Autonomous, scene-agnostic LLM agent (PydanticAI) that discovers parameters via `inspect_scene`, reads metric feedback (`dN_f`, `dH`, brightness, contrast), and iteratively proposes up to 5 improvements (10 independent runs). |

**Most visually obvious differences in the figure:**
- **Panel A ($dN_f$ ↓):** There is a dramatic step-down from **Default (`0.7061`)** and **Random search (`0.3909 ± 0.2274`)** to the two feedback-guided methods, **Scripted agent (`0.0296`)** and **Agentic (`0.0235 ± 0.0176`)**—a **96.7% reduction** in Naturalness distance relative to Default and **16.6× lower** than Random search.
- **Panels B & C (Downstream Dice ↑ and IoU ↑):** While `Scripted agent` visibly drops in both mean accuracy and stability (`Dice = 0.8203 ± 0.0494`, `IoU = 0.6980 ± 0.0669`), **Agentic (`Dice = 0.8434 ± 0.0065`, `IoU = 0.7294 ± 0.0097`)** achieves the highest mean Dice and IoU of all synthetic conditions—closely approaching the real-only reference ceiling (`0.8664` Dice / `0.7647` IoU).
- **Panel D (Computational Cost Breakdown):** Runtime per run is overwhelmingly dominated by **GraNatPy metric evaluation** (peach segment) rather than Blender EEVEE rendering (blue) or LLM reasoning (green).

### 5.2 Observable Advantages of the Agentic Approach

1. **Strongest image-realism convergence in 7D under a tight budget:** With only 6 total evaluations in a 7-parameter space, `Agentic` reaches the lowest $dN_f$ (`0.0235 ± 0.0176`), outperforming equal-budget `Random search` (`0.3909 ± 0.2274`) by more than an order of magnitude without any scene-specific hardcoded heuristics.
2. **Avoids metric–utility degradation seen in naive heuristics:** Although `Scripted agent` also lowered $dN_f$ (`0.0296`), its hardcoded tabletop-grain/bump adjustments degraded downstream real-image segmentation (`-0.0225` Dice vs. Default, high seed variance `±0.0494`). In contrast, `Agentic` improved $dN_f$ *while preserving and slightly improving downstream segmentation*, significantly outperforming both `Random search` ($\Delta\text{Dice} = +0.0019$, 95% CI `[+0.0015, +0.0024]`, $P > 0 = 1.000$; $\Delta\text{IoU} = +0.0028$, 95% CI `[+0.0021, +0.0036]`) and `Scripted agent` (`+0.0231` Dice), and edging out the hand-tuned `Default` scene ($\Delta\text{Dice} = +0.0006$, $P > 0 = 0.962$).
3. **Generalizability at negligible LLM overhead:** Unlike `Scripted agent` (which hardcodes exact node names for `oe_logo_demo.blend`), `Agentic` discovers parameters zero-shot via `inspect_scene`, adds minimal wall-clock latency compared to metric computation (Panel D), and costs only **\$0.0099 total** across all 10 runs.

### 5.3 What Speaks for Reproducibility

1. **Tight between-run convergence (`Panel A` error bars):** Across independent runs starting from scratch with no shared memory, `Agentic` achieves **12.9× lower between-run $dN_f$ standard deviation** than `Random search` (`±0.0176` vs. `±0.2274`), with a **100% improvement rate** on every completed run (`4/4` completed runs improved over Default, vs. `90%` for Random search).
2. **Low downstream training variance (`Panels B & C` error bars):** Across 5 independent U-Net training seeds (`[11, 22, 33, 44, 55]`), `Agentic` maintains tight downstream stability (`Dice ±0.0065`, `IoU ±0.0097`)—**7.6× tighter** than `Scripted agent` (`±0.0494` / `±0.0669`) and tighter than `Random search` (`±0.0089` / `±0.0133`).
3. **Controlled, deterministic experimental protocol:** Every condition starts from the same immutable `.blend` file, uses pinned Blender `5.0.1` + fixed scene randomization seeds (`probe_seed = 1001`, `final_seed = 2001`), enforces parameter bounds and validity guards outside the LLM, logs every tool call to JSONL, and transparently reports external API reliability (`40%` / `4/10` completion rate due to transient upstream `503 UNAVAILABLE` spikes during the Gemini run, isolated per repetition so failures never corrupt completed runs).

---

## 6. Reproducing These Results

From `experiments/benchmarks/oe_benchmark/`:

```bash
# 1. Prepare OE real in-domain p0 calibration (43) & validation (10) splits
python3 scripts/prepare_dataset.py --calibration-count 64 --validation-count 128 --seed 42

# 2. Run optimization baselines & LLM agent
python3 scripts/run_optimization.py --config configs/experiment.yaml --agent random
python3 scripts/run_optimization.py --config configs/experiment.yaml --agent scripted --repetitions 1
export GEMINI_API_KEY="your-key"
python3 scripts/run_optimization.py --config configs/experiment.yaml --agent llm --model google:gemini-3.5-flash-lite

# 3. Generate 128-image datasets, train 5-seed U-Nets + KID, and build benchmark_figure.svg
python3 scripts/generate_dataset.py
python3 scripts/train_segmentation.py
python3 scripts/analyse_results.py
```
