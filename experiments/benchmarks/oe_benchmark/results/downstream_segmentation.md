# Downstream Binary Foreground Segmentation Results (Held-Out Real OE Validation)

- **Model:** 3-level SmallUNet (16/32/64 ch, 512×288, BCE+Dice, Adam lr=1e-3, 30 epochs)
- **Training seeds:** `[11, 22, 33, 44, 55]` | **Held-out real validation images:** `10`

| Condition | KID ↓ | Dice ↑ | IoU ↑ | Precision | Recall |
|-----------|-------|--------|-------|-----------|--------|
| Real-only (reference) | – | 0.8664 ± 0.0120 | 0.7647 ± 0.0187 | 0.8349 | 0.9005 |
| Default | 0.69475 | 0.8428 ± 0.0029 | 0.7284 ± 0.0043 | 0.8019 | 0.8883 |
| Random search | 0.69310 | 0.8415 ± 0.0089 | 0.7266 ± 0.0133 | 0.7951 | 0.8942 |
| Scripted agent | 0.70032 | 0.8203 ± 0.0494 | 0.6980 ± 0.0669 | 0.8056 | 0.8404 |
| Agentic (google:gemini-3.5-flash-lite) | 0.69511 | 0.8434 ± 0.0065 | 0.7294 ± 0.0097 | 0.8043 | 0.8871 |

## Paired Bootstrap 95% Confidence Intervals (Image-Level)

| Comparison | $\Delta$Dice (95% CI) | $\Delta$IoU (95% CI) | P($\Delta$Dice > 0) |
|------------|----------------------|---------------------|---------------------|
| Random search vs Default | -0.0013 [-0.0020, -0.0006] | -0.0018 [-0.0028, -0.0009] | 0.000 |
| Scripted agent vs Default | -0.0225 [-0.0283, -0.0165] | -0.0304 [-0.0382, -0.0225] | 0.000 |
| Agentic (google:gemini-3.5-flash-lite) vs Default | +0.0006 [-0.0000, +0.0013] | +0.0010 [-0.0000, +0.0019] | 0.962 |
| Default vs Random search | +0.0013 [+0.0006, +0.0020] | +0.0018 [+0.0009, +0.0028] | 1.000 |
| Scripted agent vs Random search | -0.0212 [-0.0274, -0.0150] | -0.0286 [-0.0368, -0.0203] | 0.000 |
| Agentic (google:gemini-3.5-flash-lite) vs Random search | +0.0019 [+0.0015, +0.0024] | +0.0028 [+0.0021, +0.0036] | 1.000 |
