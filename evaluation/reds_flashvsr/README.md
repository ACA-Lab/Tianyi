# FlashVSR on REDS validation sequence 027

```sh
python3 evaluation/reds_flashvsr/evaluate.py --model flashvsr_tiny
python3 evaluation/reds_flashvsr/evaluate.py --model flashvsr_v11_tiny
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 evaluation/reds_flashvsr/evaluate_MUXIC500.py --model flashvsr_tiny
python3 evaluation/reds_flashvsr/evaluate_MUXIC500.py --model flashvsr_v11_tiny
```

C500 writes the three video windows and `metrics.json` to
`outputs/<model>/reds_muxic500/`. A100 uses `outputs/<model>/reds/`.
Use `--output-dir` to choose a different directory for either run.

The evaluator fetches the 100 paired REDS frames in sequence 027. The three input windows cover positions 0–40, 30–70 and 63–99 and use seeds 42, 72 and 105. The author’s input helper upsamples at 4×, center-crops to 1280 × 640 and supplies 41 input frames to each call. Its tiny decoder returns 37 output frames per window. [REDS](https://seungjunnah.github.io/Datasets/reds.html) · [Public archives](https://huggingface.co/datasets/snah/REDS/tree/62dc25d16e6f43d2214f1b365023abda86f7a0ae)

Scoring decodes the three MP4 files written by the author’s quality-6 encoder. It retains local frames 0–36, 7–36 and 4–36 respectively, covering every global position once. References are cropped to rows 40–679, matching the input crop. The reported values are the mean of 100 RGB PSNR and grayscale SSIM scores. The v1 evaluation also reports the OpenCV bicubic baseline.
