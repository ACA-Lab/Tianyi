# Watermark Remover Kontext LoRA

Each original RGB fixture supplies the width and height for its own generation call. The named adapter uses scale 1.0 and model CPU offload. The loader prepends the complete instruction in [config.json](config.json) to each fixture prompt. The Judge receives the original fixture prompt. The model uses 28 steps, guidance 2.5, automatic resizing, a maximum area of 1,048,576 pixels and the fixture’s CPU seed. The model runs in the archived BF16 FLUX.1 Kontext stack with Diffusers 0.39.0 and Transformers 4.56.0. [LoRA revision](https://huggingface.co/prithivMLmods/Kontext-Watermark-Remover/tree/551779e04e9f40720824b99e70fee253682dc91d) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/watermark_remover_kontext_lora/run.sh \
  --image /workspace/tianyi/models/watermark_remover_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model watermark_remover_kontext_lora
```

Archived run `M001573-edit-215` generated and scored all 50 images. Its ImgEdit Judge mean was **3.31/5 (0.662)**. The 16 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
