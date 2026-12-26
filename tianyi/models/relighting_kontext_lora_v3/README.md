# Relighting Kontext LoRA v3

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model and Judge both receive the original fixture instruction. [LoRA revision](https://huggingface.co/kontext-community/relighting-kontext-dev-lora-v3/tree/8da7b17cb6b6e51be970b038d10e96a2539d7bd3) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/relighting_kontext_lora_v3/run.sh \
  --image /workspace/tianyi/models/relighting_kontext_lora_v3/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model relighting_kontext_lora_v3
```

Archived run `M001026-edit-10` generated and scored all 50 images. Its ImgEdit Judge mean was **3.50/5 (0.7)**. The 17 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
