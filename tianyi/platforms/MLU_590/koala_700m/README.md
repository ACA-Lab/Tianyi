# KOALA 700M on MLU590

[KOALA 700M](https://huggingface.co/etri-vilab/koala-700m/tree/5e73a318a1ee1b97cc31fd50f09ac13e018c0b63) uses a smaller U-Net with the SDXL text encoders and VAE. The launcher downloads the pinned Diffusers snapshot from Hugging Face. The MLU path runs eight U-Net convolutions as FP32 matrix products and casts their outputs back to FP16.

## Inference

```sh
bash tianyi/platforms/MLU_590/koala_700m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both platforms use 512 × 512 output, 50 Euler steps, guidance 7.5 and CPU-seeded initial noise.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model koala_700m
```

The archived GenEval scores over 100 prompts were 0.31250 on MLU590 and 0.32500 on A100.
