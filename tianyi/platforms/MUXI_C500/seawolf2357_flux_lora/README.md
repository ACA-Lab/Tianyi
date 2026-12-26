# seawolf2357 FLUX LoRA on MetaX C500

This text-to-image LoRA runs on FLUX.1-dev. C500 uses the shared A100
inference code with BF16, CPU offload, 512 × 512 images, 20 steps, guidance
3.5 and a sequence limit of 256. The launcher downloads the
[FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)
and [LoRA](https://huggingface.co/seawolf2357/nsfw-detection/tree/968a2a3a0b085e622e1f40c786553bb42acc4c0f)
on first use.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

```bash
tianyi/platforms/MUXI_C500/seawolf2357_flux_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) uses the same 100 prompts
and seeds 42–141 as A100. C500 generates the images and the CPU scorer checks
single-object and two-object composition. The archived scores were 0.91875 on
C500 and 0.9375 on A100.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seawolf2357_flux_lora
```
