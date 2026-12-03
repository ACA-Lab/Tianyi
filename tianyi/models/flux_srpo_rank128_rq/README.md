# FLUX SRPO Rank-128 R&Q LoRA

Apply the SRPO Rank-128 R&Q LoRA to FLUX.1-dev on one A100. The archived settings used FP16 with GPU placement and FP32 VAE decoding, 1024 × 1024 pixels and 28 steps. Guidance was 3.5 with a CPU generator. This run used the rank-128 R&Q FP16 file from the SRPO collection. [Adapter](https://huggingface.co/Alissonerdx/flux.1-dev-SRPO-LoRas/tree/7486a566d9a17912a51b6509d22a2ee570dd95ef) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_srpo_rank128_rq/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_srpo_rank128_rq/bench.png
```

GenEval accepted 78/80 single-object images and 20/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_srpo_rank128_rq
```
