# SSD-1B on MLU590

SSD-1B is a distilled SDXL text-to-image model. The launcher downloads the pinned FP16 components and reuses the A100 sampling settings: 1024 × 1024, 50 Euler steps and guidance 9. The random generator runs on the accelerator with the supplied seed. VAE slicing and tiling limit memory use during decoding. [Checkpoint](https://huggingface.co/segmind/SSD-1B/tree/60987f37e94cd59c36b1cba832b9f97b57395a10) · [Sampling settings](../../../models/ssd_1b/config.json)

## Inference

```sh
bash tianyi/platforms/MLU_590/ssd_1b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ssd_1b/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ssd_1b
```

The evaluator generates the 100 GenEval images on MLU590 and runs the detector on CPU.

With TF32 matrix multiplication disabled on both platforms, the GenEval scores were 0.85000 on MLU590 and 0.81875 on A100.
