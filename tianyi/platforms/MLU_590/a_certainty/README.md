# A Certainty on MLU590

A Certainty is a Stable Diffusion checkpoint for anime illustrations. The launcher downloads the pinned Diffusers components. Inference shares A100's settings for FP16 denoising, FP32 VAE decoding, 512 × 512 output, 50 DDIM steps, guidance 7.5 and a CPU noise generator. [A Certainty weights](https://huggingface.co/JosephusCheung/ACertainty/tree/43955a542fa0c6a2c7265e62684e9949917433f7)

## Inference

```sh
bash tianyi/platforms/MLU_590/a_certainty/run.sh --prompt 'an illustration of a bench on a quiet street' --seed 42 --output /outputs/a_certainty/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model a_certainty
```

The archived GenEval scores over 100 prompts were 0.69375 on MLU590 and 0.69375 on A100.
