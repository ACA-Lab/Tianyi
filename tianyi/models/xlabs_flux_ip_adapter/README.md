# XLabs FLUX IP-Adapter

Generate an image on one A100 using a reference photograph and a text prompt. Place the input image under the checkout's `outputs` directory.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/xlabs_flux_ip_adapter/run.sh --image /workspace/tianyi/models/xlabs_flux_ip_adapter/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/xlabs_flux_ip_adapter/bench.png
```

XLabs projects the CLIP ViT-L/14 reference embedding to 4 tokens. The BF16 FLUX.1-dev backbone uses CPU offload. The archived run used 512 × 512, 20 steps, guidance 4, true guidance 3, IP scale 1.5 and a CUDA noise generator. [IP-Adapter](https://huggingface.co/XLabs-AI/flux-ip-adapter/tree/18f6940238ab5dc3744df7a8e30315892279d5f9) · [CLIP encoder](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) · [Sampling settings](config.json)

```sh
python3 evaluation/geneval/evaluate.py --model xlabs_flux_ip_adapter
```

The archived test used 100 GenEval prompts with 93 class-matched COCO photographs and seven two-object composites. Some inspected outputs were very dark, blurred or distorted. All outputs were scored. GenEval accepted 44/80 single-object and 3/20 two-object images, giving mean category accuracy **0.35**. [Reference photographs and crop coordinates](../../../evaluation/geneval/coco_val2014.jsonl) · [GenEval protocol](../../../evaluation/geneval/README.md)
