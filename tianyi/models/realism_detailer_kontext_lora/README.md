# Realism Detailer Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA at scale 1. Each RGB input is cropped and resized to 768 × 512 with Lanczos and centering (0.5, 0.25). Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 393,216 pixels, disabled automatic resizing and each fixture's CUDA seed. The model and Judge both receive the original fixture instruction. [LoRA revision](https://huggingface.co/fal/Realism-Detailer-Kontext-Dev-LoRA/tree/27fd32f534bcbf0e9042edbda8ccf354f305c7f5) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/realism_detailer_kontext_lora/run.sh \
  --image /workspace/tianyi/models/realism_detailer_kontext_lora/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model realism_detailer_kontext_lora
```

The released adapter contains only the final output projection of the two final-layer branches. Its two tensors use the archived Diffusers projection mapping. The loader uses the pinned converter for the remaining layers.

Archived run `M000635-edit-24` generated and scored all 50 images. Its ImgEdit Judge mean was **2.53/5 (0.506)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
