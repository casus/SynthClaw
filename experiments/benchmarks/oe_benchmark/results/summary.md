# SynthClaw OE Benchmark — Quantitative Results

- **Engine:** `EEVEE` | **Resolution:** `640x360` | **Probe images/candidate:** `4` | **Max candidates/run:** `6` | **Calibration images:** `43`

| Method | Runs | Completion Rate | Improved Rate | $dN_f$ ↓ | $\Delta dN_f$ ↑ | $dH$ ↓ | KID ↓ | Dice ↑ | IoU ↑ | Runtime / Run (s) | Cost (USD) |
|--------|------|-----------------|---------------|----------|------------------|--------|-------|--------|-------|-------------------|------------|
| Default | 1 | 100% (1/1) | 0% | 0.7061 ± 0.0000 | 0.0000 ± 0.0000 | 2.4481 ± 0.0000 | 0.6948 | 0.8428 ± 0.0029 | 0.7284 ± 0.0043 | 23.49 ± 0.00 | $0.0000 |
| Random search | 10 | 100% (10/10) | 90% | 0.3909 ± 0.2274 | 0.3153 ± 0.2274 | 2.4966 ± 0.0698 | 0.6931 | 0.8415 ± 0.0089 | 0.7266 ± 0.0133 | 123.68 ± 20.84 | $0.0000 |
| Scripted agent | 1 | 100% (1/1) | 100% | 0.0296 ± 0.0000 | 0.6766 ± 0.0000 | 2.4965 ± 0.0000 | 0.7003 | 0.8203 ± 0.0494 | 0.6980 ± 0.0669 | 141.42 ± 0.00 | $0.0000 |
| Agentic (google:gemini-3.5-flash-lite) | 10 | 40% (4/10) | 100% | 0.0235 ± 0.0176 | 0.6826 ± 0.0176 | 2.4670 ± 0.0212 | 0.6951 | 0.8434 ± 0.0065 | 0.7294 ± 0.0097 | 70.17 ± 79.01 | $0.0099 |

*All $dN_f$ and $dH$ values are reported as mean ± std across independent runs. Lower $dN_f$ and $dH$ indicate closer distributional match to real OE calibration photographs.*
