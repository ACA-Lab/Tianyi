# FLUX SRPO Rank-128 R&Q LoRA on MLU590

This [SRPO LoRA](https://huggingface.co/Alissonerdx/flux.1-dev-SRPO-LoRas/tree/7486a566d9a17912a51b6509d22a2ee570dd95ef) applies the rank-128 R&Q adapter to FLUX.1-dev. The A100 and MLU590 launchers use the same adapter conversion, including both final-layer projections. Inference keeps the unfused adapter on one MLU590, runs the denoiser in FP16 and decodes the VAE in FP32.

## Inference

```sh
bash tianyi/platforms/MLU_590/flux_srpo_rank128_rq/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The launcher downloads the pinned adapter from Hugging Face and the FLUX.1-dev base from ModelScope. Both platforms use 1024 × 1024 output, 28 FlowMatch Euler steps, guidance 3.5 and CPU-seeded noise.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_srpo_rank128_rq
```

GenEval scores the first 100 prompts, one image per prompt. The A100 archive scored 0.98750 and the MLU590 retest scored 0.99375.
