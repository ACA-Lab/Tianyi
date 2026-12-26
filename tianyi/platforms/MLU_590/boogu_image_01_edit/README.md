# Boogu Image 0.1 Edit on MLU590

[Boogu Image 0.1 Edit](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit) edits a photo from a text instruction. The original image determines the output size. The [A100 configuration](../../../models/boogu_image_01_edit/config.json) sets 50 denoising steps, text guidance 4 and image guidance 1.

## Inference

The launcher downloads the BF16 weights and moves each component from host memory to one MLU590 when needed.

Example input · [castle.jpg](../../../models/boogu_image_01_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/boogu_image_01_edit/run.sh \
  --image /workspace/tianyi/models/boogu_image_01_edit/castle.jpg \
  --prompt 'Turn this image into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model boogu_image_01_edit
```

The command downloads [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit), pairs each instruction with its source photo and runs the judge on MLU590. The 50 edits use seeds 42–91. A separate comparison with the same A100 judge for both sets of edits gave normalized means of **0.832** for MLU590 and **0.794** for A100.
