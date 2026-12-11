# A Certain Model on MLU590

[A Certain Model](https://huggingface.co/JosephusCheung/ACertainModel/tree/02fc9a2dccf7ebce834fb17f53a304dc77d679ba) is a Stable Diffusion checkpoint for anime illustrations. The launcher downloads the pinned Diffusers components. It shares the A100 setup for FP16 denoising, FP32 VAE decoding, 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU noise generator.

## Inference

```sh
bash tianyi/platforms/MLU_590/a_certain_model/run.sh --prompt 'an anime illustration of a bench' --seed 42 --output /outputs/a_certain_model/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model a_certain_model
```

The archived GenEval scores over 100 prompts were 0.70625 on MLU590 and 0.73125 on A100.
