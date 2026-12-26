# Boogu Image 0.1 Edit Turbo on MLU590

[Boogu Edit Turbo](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit-Turbo) edits a photograph from a text instruction in four denoising steps. It uses the source image to choose the output size.

## Inference

The launcher downloads the BF16 checkpoint from Hugging Face and moves each component onto one MLU590 when needed. Both text and image guidance are 1.0 in the [shared configuration](../../../models/boogu_image_01_edit_turbo/config.json).

Example input · [castle.jpg](../../../models/boogu_image_01_edit_turbo/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/boogu_image_01_edit_turbo/run.sh \
  --image /workspace/tianyi/models/boogu_image_01_edit_turbo/castle.jpg \
  --prompt 'Turn this image into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model boogu_image_01_edit_turbo
```

The command downloads [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) and runs the judge on MLU590. It pairs each instruction with its source photo and uses seeds 42–91. Scoring both sets of 50 edits with the same A100 judge gave normalized means of **0.806** for MLU590 and **0.790** for A100.
