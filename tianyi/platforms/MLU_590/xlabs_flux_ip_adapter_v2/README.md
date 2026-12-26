# XLabs FLUX IP-Adapter v2 on MLU590

[IP-Adapter v2](https://huggingface.co/XLabs-AI/flux-ip-adapter-v2/tree/d1507fa7314df9f7dbe30a1e9659e5e634a58464) projects a reference photo into 16 tokens that guide FLUX.1-dev alongside the prompt. The [A100 settings](../../../models/xlabs_flux_ip_adapter_v2/config.json) use 768 × 768, 30 steps, guidance 4, true guidance 3 and IP scale 1.5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the adapter and CLIP ViT-L/14 from Hugging Face and the [FLUX weights](../../../models/xlabs_controlnet/base.json) from ModelScope. The MLU runs BF16 inference with CPU offload.

Example input · [bench.jpg](../../../models/xlabs_flux_ip_adapter_v2/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/xlabs_flux_ip_adapter_v2/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_ip_adapter_v2/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/xlabs_flux_ip_adapter_v2/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) pairs 100 prompts with class-matched COCO val2014 references, including seven composites. The CPU scorer checks object presence. The mean across the single-object and two-object categories was **0.1625** on MLU590 and **0.16875** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xlabs_flux_ip_adapter_v2
```
