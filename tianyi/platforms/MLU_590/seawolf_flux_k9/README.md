# Seawolf K9 on MLU590

[Seawolf K9](https://huggingface.co/seawolf2357/flux-lora-military-artillery-k9/tree/e0697018338236296713f268ec55d7d4c737661b) is a LoRA for [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev). It adds the K9 vehicle to the model's vocabulary. The launcher downloads the adapter from Hugging Face and the base model from ModelScope.

## Inference

The example generates a 1024 × 1024 image in 28 FlowMatch Euler steps at guidance 3.5. The generator draws noise on CPU. The transformer uses FP16 and the VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/seawolf_flux_k9/run.sh --prompt 'A vehicle parked in front of a museum' --seed 42 --output /outputs/vehicle.png
```

## Evaluation

GenEval uses the first 100 prompts unchanged with seeds 42–141. The final score averages single-object and two-object accuracy.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model seawolf_flux_k9
```
