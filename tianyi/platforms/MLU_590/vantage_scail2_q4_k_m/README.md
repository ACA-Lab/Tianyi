# Vantage SCAIL-2 Q4_K_M

[Vantage SCAIL-2][weights] animates a reference image using aligned RGB and
pose frames. The workflow uses 40 Euler steps at CFG 5, and creates a
512 × 896 video with 33 frames at 24 FPS. Weights download from Hugging Face.

Put `reference.png` and `prompt.txt` in `outputs/example/`. Add 33 aligned
PNGs named `frame_001.png` through `frame_033.png` to each of its
`driving/` and `pose/` subdirectories.

```bash
tianyi/platforms/MLU_590/vantage_scail2_q4_k_m/run.sh \
  --sample-dir /outputs/example --seed 42 --output /outputs/video.mp4
```

The evaluator downloads 15 [X-Dance][dataset] pairs and samples 33 aligned
frames per pair. Inference runs on MLU590. The archived DWPose scorer uses
ONNX Runtime's CPU provider in the same image and writes PCK@0.20 plus
detection coverage to `dwp_pose_adherence.json`.

```bash
python3 evaluation/scail2_xdance_pose/evaluate_MLU590.py --model vantage_scail2_q4_k_m
```

[weights]: https://huggingface.co/vantagewithai/SCAIL-2-GGUF-ComfyUI
[dataset]: https://huggingface.co/datasets/MCG-NJU/X-Dance
