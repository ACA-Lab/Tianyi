# Hanbok FLUX LoRA on MLU590

Hanbok is a FLUX.1-dev LoRA for images featuring Korean traditional clothing. The launcher downloads the pinned adapter and base weights. Both platforms use FP16 denoising, FP32 VAE decoding, 1024 × 1024 output, 28 FlowMatch Euler steps, guidance 3.5 and a CPU noise generator. [Adapter](https://huggingface.co/seawolf2357/hanbok/tree/50baf043eb36e5c73cb91dbb9bdd9549a09bb592) · [Base weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

## Inference

```sh
bash tianyi/platforms/MLU_590/flux_hanbok_lora/run.sh --prompt 'a portrait of a woman wearing a hanbok' --seed 42 --output /outputs/flux_hanbok_lora/portrait.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_hanbok_lora
```

The archived GenEval scores over 100 prompts were 0.88750 on MLU590 and 0.86250 on A100.
