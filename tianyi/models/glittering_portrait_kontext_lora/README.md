# Glittering Portrait Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. Each RGB input is center-cropped and resized to 512 × 512 with Lanczos. Sampling uses the FlowMatch Euler scheduler, 20 steps, guidance 3.5, a maximum area of 262,144 pixels, disabled automatic resizing and each fixture's CUDA seed. The model receives the prefix `Glittering Portrait` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/ilkerzgi/Glittering-Portrait-Kontext-Dev-Lora/tree/4f2b8c3abce05e0c631ac2247cd10a697ece0eba) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/glittering_portrait_kontext_lora/run.sh \
  --image /workspace/tianyi/models/glittering_portrait_kontext_lora/portrait.jpg \
  --prompt 'Add glitter around the eyes.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model glittering_portrait_kontext_lora
```

Archived run `M000891-edit-11` generated and scored all 50 images. Its ImgEdit Judge mean was **3.02/5 (0.604)**. The 11 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
