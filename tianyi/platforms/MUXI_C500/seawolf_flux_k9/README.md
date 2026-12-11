# Seawolf K9 FLUX.1 LoRA on MetaX C500

The K9 LoRA is a text-to-image adapter for FLUX.1-dev. It uses
the shared BF16 model with CPU offload and 20 FlowMatch Euler steps
at 512 × 512. The launcher downloads the adapter and base weights.
[Adapter](https://huggingface.co/seawolf2357/flux-lora-military-artillery-k9/tree/e0697018338236296713f268ec55d7d4c737661b) · [Base weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Run from the repository root with the shared C500 image and an
allocated render node.

```sh
tianyi/platforms/MUXI_C500/seawolf_flux_k9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run GenEval on the same 100 prompts and seeds as A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seawolf_flux_k9
```

[Evaluation](../../../../evaluation/geneval/README.md)
