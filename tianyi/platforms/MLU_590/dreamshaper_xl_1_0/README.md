# DreamShaper XL 1.0 on MLU590

DreamShaper XL 1.0 is an SDXL model for text-to-image generation. The launcher downloads the pinned Diffusers weights and shares A100's settings for FP16 weights, 512 × 512 output, 50 DEIS steps, guidance 7.5 and CPU noise generation. [Model weights](https://huggingface.co/Lykon/dreamshaper-xl-1-0/tree/41e6644752a8c9aa63930e6043c4fd83c7708420)

## Inference

```sh
bash tianyi/platforms/MLU_590/dreamshaper_xl_1_0/run.sh --prompt 'a watercolor painting of a bench' --seed 42 --output /outputs/dreamshaper_xl_1_0/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dreamshaper_xl_1_0
```

The archived GenEval scores over 100 prompts were 0.53125 on MLU590 and 0.54375 on A100.
