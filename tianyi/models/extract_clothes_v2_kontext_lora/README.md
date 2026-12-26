# Extract Clothes Kontext LoRA V2

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model and Judge both receive the original fixture instruction. [LoRA revision](https://huggingface.co/Tagbliton/kontext_extract_clothes_lora/tree/0b2dad5a4d473bac7f3769c0710f01f094b94558) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [mannequin.png](mannequin.png)

```sh
bash tianyi/models/extract_clothes_v2_kontext_lora/run.sh \
  --image /workspace/tianyi/models/extract_clothes_v2_kontext_lora/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model extract_clothes_v2_kontext_lora
```

Archived run `M002002-edit-07` generated and scored all 50 images. Its ImgEdit Judge mean was **3.67/5 (0.734)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
