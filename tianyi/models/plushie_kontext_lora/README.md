# Plushie Kontext LoRA

The A100 runner uses the BF16 FLUX.1 Kontext [dev] base with model CPU offload and the released LoRA. The runner passes the complete RGB fixture to the pipeline. The pipeline selects the output dimensions from the input aspect ratio. Sampling uses the FlowMatch Euler scheduler, 28 steps, guidance 2.5, a maximum area of 1,048,576 pixels, enabled automatic resizing and each fixture's CPU seed. The model receives the prefix `Convert to plushie style` followed by the fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/fal/Plushie-Kontext-Dev-LoRA/tree/e0fd0c8adcac5e3d1a6b1e6276332fdf31bd2e45) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/plushie_kontext_lora/run.sh \
  --image /workspace/tianyi/models/plushie_kontext_lora/avatar.png \
  --prompt 'Turn the character into a plush toy.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model plushie_kontext_lora
```

Archived run `M000633-edit-05` generated and scored all 50 images. Its ImgEdit Judge mean was **2.48/5 (0.496)**. The 8 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
