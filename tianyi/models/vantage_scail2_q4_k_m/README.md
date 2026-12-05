# Vantage SCAIL-2 Q4_K_M

This [SCAIL-2 checkpoint](https://huggingface.co/vantagewithai/SCAIL-2-GGUF-ComfyUI) takes a reference image, driving RGB frames and aligned pose frames. The archived workflow used 40 Euler steps at CFG 5.0 and output 33 frames at 512 × 896 and 24 FPS.

```bash
scripts/run_a100.sh a100-cu124-ort1202 python -m evaluation.scail2_xdance_pose.evaluate --prepare-only
tianyi/models/vantage_scail2_q4_k_m/run.sh
scripts/run_a100.sh a100-cu124-ort1202 python -m evaluation.scail2_xdance_pose.evaluate
```

The evaluator downloads the 15 frozen [X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance) pairs and uniformly samples 33 aligned frames per pair. The archived **0.532572** is DWPose PCK@0.20, averaged over the 15 clips. The detector estimates joints in both the driving and generated frames. The reference and generated detection coverage was 95.56% and 98.79%, respectively.
