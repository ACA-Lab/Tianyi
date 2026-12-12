# AuraFlow v0.3 on MLU590

AuraFlow v0.3 is a text-to-image diffusion model. The MLU590 entry uses the published checkpoint, FP16 denoising and FP32 VAE decoding. It shares the A100 benchmark settings of 768 × 768, 20 FlowMatch Euler steps and guidance 3.5. Seeds use the MLU generator. [Checkpoint](https://huggingface.co/fal/AuraFlow-v0.3/tree/2cd8588f04c886002be4571697d84654a50e3af3)

## Inference

```sh
tianyi/platforms/MLU_590/aura_flow_v0_3/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model aura_flow_v0_3
```
