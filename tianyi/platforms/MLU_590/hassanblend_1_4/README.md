# HassanBlend 1.4 on MLU590

[HassanBlend 1.4](https://huggingface.co/hassanblend/hassanblend1.4/tree/b486f1b5c624e7647a94eb8298943aa528aa6641) is a Stable Diffusion 1.5 merge for photorealistic text-to-image generation. The launcher downloads the pinned Diffusers checkpoint from Hugging Face. Both platforms use FP16, 512 × 512 output, 20 requested PNDM steps and guidance 7.5.

## Inference

```sh
bash tianyi/platforms/MLU_590/hassanblend_1_4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hassanblend_1_4
```

The archived GenEval scores over 100 prompts were 0.68750 on MLU590 and 0.68125 on A100.
