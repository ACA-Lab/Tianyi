# Evt V4 Preview on MLU590

Evt V4 Preview is a Stable Diffusion checkpoint for text-to-image generation. The launcher downloads the pinned Diffusers components. Inference shares A100's settings for FP16 denoising, FP32 VAE decoding, 512 × 512 output, 50 PNDM steps, guidance 7.5 and a CPU noise generator. [Evt V4 Preview weights](https://huggingface.co/haor/Evt_V4-preview/tree/e15a21dec14e2555792dca28c19f5d6ba44c0bd6)

## Inference

```sh
bash tianyi/platforms/MLU_590/evt_v4_preview/run.sh --prompt 'an illustration of a bench on a quiet street' --seed 42 --output /outputs/evt_v4_preview/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model evt_v4_preview
```

The archived GenEval scores over 100 prompts were 0.59375 on MLU590 and 0.62500 on A100.
