# Glass Prism Kontext LoRA

The full original RGB image is passed to the pipeline. The BF16 FLUX.1 Kontext [dev] pipeline uses model CPU offload, its FlowMatch Euler scheduler, 25 steps and guidance 3.5. It generates 512 × 512 pixels with each fixture's CPU seed. The archived adapter weight is 1.0. The model receives `make this object a glass prism with reflections` before each fixture instruction. The Judge receives the original instruction. [LoRA revision](https://huggingface.co/drbaph/GlassPrism-kontext-LoRA/tree/428cf65289540b0d1cc3654ce7ae8ad5dec73054) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/glass_prism_kontext_lora/run.sh \
  --image /workspace/tianyi/models/glass_prism_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model glass_prism_kontext_lora
```

Archived run `M000523-edit-08` generated and scored all 50 images. Its ImgEdit Judge mean was **2.33/5 (0.466)**. The 9 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
