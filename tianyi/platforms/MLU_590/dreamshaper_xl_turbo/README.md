# DreamShaper XL Turbo on MLU590

[DreamShaper XL Turbo](https://huggingface.co/Lykon/dreamshaper-xl-turbo/tree/402d2e0210f3d6ea01d91a4485869f31be633dca) is an SDXL text-to-image model. The launcher downloads the pinned FP16 weights and uses the same FP32 VAE decode as A100. Both launchers use 512 × 512 output, 50 Euler steps, guidance 7.5 and a CPU noise generator for the archived evaluation.

## Inference

```sh
bash tianyi/platforms/MLU_590/dreamshaper_xl_turbo/run.sh --prompt 'a watercolor painting of a bench' --seed 42 --output /outputs/dreamshaper_xl_turbo/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_xl_turbo
```

The archived GenEval score was 0.76875 on both platforms over 100 prompts.
