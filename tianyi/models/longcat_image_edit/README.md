# LongCat-Image-Edit

M001255 edits an RGB image using a text instruction. Its A100 run used `LongCatImageEditPipeline` in BF16 with model CPU offload, 50 steps, guidance 4.5 and an empty negative prompt. The pipeline chooses the output dimensions from the input. [Checkpoint and model card](https://huggingface.co/meituan-longcat/LongCat-Image-Edit/tree/7b54ef423aa7854be7861600024be5c56ab7875a)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/longcat_image_edit/run.sh \
  --image /workspace/tianyi/models/longcat_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model longcat_image_edit
```

The archived ImgEdit-Bench run scored all 50 original instructions using seeds 42–91. Its judge mean was **3.95/5 = 0.79**, including 14 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
