# RealVisXL v3.0 on MLU590

[RealVisXL v3.0](https://huggingface.co/SG161222/RealVisXL_V3.0/tree/5dd66d6fe796ff7b5a31595e5d0ac2f6a39e7ad9) is a photorealistic SDXL checkpoint. The launcher downloads the single-file checkpoint and the pinned SDXL base configuration and text encoders from Hugging Face. Both platforms use FP32, 1024 × 1024 output, 25 Euler Ancestral steps and guidance 7.

## Inference

```sh
bash tianyi/platforms/MLU_590/realvis_xl_v3_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realvis_xl_v3_0
```

The archived GenEval scores over 100 prompts were 0.87500 on MLU590 and 0.87500 on A100.
