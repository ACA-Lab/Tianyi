# XLabs FLUX IP-Adapter on MLU590

[XLabs IP-Adapter](https://huggingface.co/XLabs-AI/flux-ip-adapter/tree/18f6940238ab5dc3744df7a8e30315892279d5f9) turns a reference photo into four tokens that guide FLUX.1-dev alongside the prompt. The [A100 configuration](../../../models/xlabs_flux_ip_adapter/config.json) sets 512 × 512, 20 steps, guidance 4, true guidance 3 and IP scale 1.5.

## Inference

Place the photo at `outputs/reference.jpg`. The first run downloads the adapter and CLIP vision encoder from Hugging Face and the [FLUX weights](../../../models/xlabs_controlnet/base.json) from ModelScope. For a new cache, build the [shared noise tables](../chronoedit_14b/README.md#inference) once on an A100.

```sh
bash tianyi/platforms/MLU_590/xlabs_flux_ip_adapter/run.sh \
    --image /outputs/reference.jpg --prompt 'a photo of a bench' \
    --seed 42 --output /outputs/xlabs_flux_ip_adapter/bench.png
```

The MLU runs the BF16 transformer with CPU offload. The CLIP text encoder processes attention weights in blocks of 64 keys and accumulates the weighted values in FP32.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xlabs_flux_ip_adapter
```

[GenEval](../../../../evaluation/geneval/) uses 93 individual COCO photos and seven composites made from the [specified crops](../../../../evaluation/geneval/coco_val2014.jsonl). The CPU scorer evaluates all 100 outputs. The reference scores were 0.3500 on A100 and 0.3625 on MLU590.
