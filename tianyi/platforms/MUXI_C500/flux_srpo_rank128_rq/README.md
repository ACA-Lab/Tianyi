# FLUX SRPO Rank-128 R&Q on MetaX C500

This SRPO LoRA adapts FLUX.1-dev for text-to-image generation. The runner downloads the fixed base and LoRA releases and loads the LoRA with the final-layer scaling used in the A100 run. Both platforms use FP16 inference, FP32 VAE decoding, and a CPU generator for 1024 × 1024 images. [LoRA release](https://huggingface.co/Alissonerdx/flux.1-dev-SRPO-LoRas/tree/7486a566d9a17912a51b6509d22a2ee570dd95ef) · [Inference settings](../../../models/flux_srpo_rank128_rq/config.json)

## Inference

Use the [shared C500 image](../../../../dockerfiles/README.md).

```sh
bash tianyi/platforms/MUXI_C500/flux_srpo_rank128_rq/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_srpo_rank128_rq/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_srpo_rank128_rq
```

Both platforms scored 0.9875 on the same 100 prompts using 28 FlowMatch Euler steps and guidance scale 3.5. See the [GenEval guide](../../../../evaluation/geneval/README.md) for the prompts and detector setup.
