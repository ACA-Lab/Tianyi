# Seawolf K9 FLUX.1 LoRA

The K9 LoRA is a text-to-image adapter for FLUX.1-dev. The archived
GenEval run used the BF16 base with CPU offload, 20 FlowMatch Euler
steps, guidance 3.5 and a GPU seed to generate 512 × 512 images.
[Adapter](https://huggingface.co/seawolf2357/flux-lora-military-artillery-k9/tree/e0697018338236296713f268ec55d7d4c737661b) · [Base weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

```sh
bash tianyi/models/seawolf_flux_k9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 evaluation/geneval/evaluate.py --model seawolf_flux_k9
```

The 100-prompt GenEval run scored **0.86875**.
[Evaluation](../../../evaluation/geneval/README.md)
