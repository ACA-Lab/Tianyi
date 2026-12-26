# Realism Detailer Kontext LoRA on MLU590

[Realism Detailer](https://huggingface.co/fal/Realism-Detailer-Kontext-Dev-LoRA)
adds fine details to portraits. The runner loads the BF16 FLUX.1 Kontext [dev]
base from ModelScope and the LoRA from Hugging Face at scale 1. It crops the
source to 768 × 512, keeping more of the upper part of the frame.

## Inference

Use a portrait in the repository root. The A100 and MLU590 runners share
the same crop, 20 FlowMatch Euler steps and guidance 3.5.

Example input · [portrait.jpg](../../../models/realism_detailer_kontext_lora/portrait.jpg)

```bash
bash tianyi/platforms/MLU_590/realism_detailer_kontext_lora/run.sh \
  --image /workspace/tianyi/models/realism_detailer_kontext_lora/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/detail.png
```

## Evaluation

ImgEdit runs 50 edits with each original instruction and scores the results
with the ImgEdit Judge.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model realism_detailer_kontext_lora
```
