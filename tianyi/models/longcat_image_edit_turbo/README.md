# LongCat-Image-Edit-Turbo

M001256 edits an RGB image using a text instruction. Its A100 run used `LongCatImageEditPipeline` in BF16 with model CPU offload, 8 steps, guidance 1 and an empty negative prompt. The pipeline chooses the output dimensions from the input. [Checkpoint and model card](https://huggingface.co/meituan-longcat/LongCat-Image-Edit-Turbo/tree/6a7262de5549f0bf0ec54c08ef7d283ef41f3214)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/longcat_image_edit_turbo/run.sh \
  --image /workspace/tianyi/models/longcat_image_edit_turbo/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model longcat_image_edit_turbo
```

The archived ImgEdit-Bench run scored all 50 original instructions using seeds 42–91. Its judge mean was **3.99/5 = 0.798**, including 13 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
