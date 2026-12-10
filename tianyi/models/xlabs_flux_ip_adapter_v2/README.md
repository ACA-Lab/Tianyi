# XLabs FLUX IP-Adapter v2

Generate an image on one A100 using a reference photograph and a text prompt. Place the input image under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/xlabs_flux_ip_adapter_v2/run.sh --image /workspace/tianyi/models/xlabs_flux_ip_adapter_v2/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/xlabs_flux_ip_adapter_v2/bench.png
```

XLabs projects the CLIP ViT-L/14 reference embedding to 16 tokens. The BF16 FLUX.1-dev backbone uses CPU offload. The archived run used 768 × 768, 30 steps, guidance 4, true guidance 3, IP scale 1.5 and a CUDA noise generator. [IP-Adapter](https://huggingface.co/XLabs-AI/flux-ip-adapter-v2/tree/d1507fa7314df9f7dbe30a1e9659e5e634a58464) · [CLIP encoder](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) · [Sampling settings](config.json)

```sh
python3 evaluation/geneval/evaluate.py --model xlabs_flux_ip_adapter_v2
```

The archived test used 100 GenEval prompts with 93 class-matched COCO photographs and seven two-object composites. Some inspected outputs appeared nearly white or had little contrast. All outputs were scored. GenEval accepted 19/80 single-object and 2/20 two-object images, giving mean category accuracy **0.16875**. [Reference photographs and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)
