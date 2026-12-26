# LongCat-Image-Edit-Turbo on MLU590

LongCat-Image-Edit-Turbo edits a source image from a text instruction. It uses the original RGB image, runs eight BF16 denoising steps with guidance 1, and lets the pipeline choose the output size. Text encoding, denoising, and decoding use the MLU, with components moved between host memory and the card as needed. The runner fetches the [author's checkpoint](https://huggingface.co/meituan-longcat/LongCat-Image-Edit-Turbo/tree/6a7262de5549f0bf0ec54c08ef7d283ef41f3214).

Example input · [castle.jpg](../../../models/longcat_image_edit_turbo/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/longcat_image_edit_turbo/run.sh \
  --image /workspace/tianyi/models/longcat_image_edit_turbo/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 43 --output /outputs/output.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model longcat_image_edit_turbo
```

Evaluation uses the fixed 50-image ImgEdit-Bench subset and its original AutoProcessor settings. See the [evaluation protocol](../../../../evaluation/imgedit/README.md).
