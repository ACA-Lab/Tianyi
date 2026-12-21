# Seawolf K9 FLUX.1 LoRA on MLU590

[Seawolf K9](https://huggingface.co/seawolf2357/flux-lora-military-artillery-k9) is a FLUX.1-dev LoRA for generating images of the K9 self-propelled howitzer. It uses the [A100 settings](../../../models/seawolf_flux_k9/config.json) to generate 512 × 512 images in 20 FlowMatch Euler steps with guidance 3.5.

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face. The noise generator uses the [shared A100 tables](../chronoedit_14b/README.md#inference).

The MLU runs each active component in BF16. Inactive weights stay in host memory. T5 computes the variance in FP32 and rounds to BF16 before applying the learned scale.

```sh
bash tianyi/platforms/MLU_590/seawolf_flux_k9/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model seawolf_flux_k9
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. The same CPU detector scored 0.8625 on the MLU590 images and 0.86875 on the A100 images.
