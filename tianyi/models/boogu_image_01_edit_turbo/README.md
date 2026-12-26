# Boogu Image 0.1 Edit Turbo

Edit an image using the [Boogu Image 0.1 Edit Turbo checkpoint](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit-Turbo/tree/132a0ab9051b42c1d9be4919a68873d1f132c0c8). The A100 run used BF16 with model CPU offload, four DMD sampling steps and text guidance 1.0. Output size follows the reference image. [Generation settings](config.json)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/boogu_image_01_edit_turbo/run.sh --image /workspace/tianyi/models/boogu_image_01_edit_turbo/castle.jpg --prompt 'Turn this image into a watercolor painting.' --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/imgedit/evaluate.py --model boogu_image_01_edit_turbo
```

The normalized ImgEdit Judge mean was **0.790** with 50 distinct source images. The earlier run `M000256-edit-24` reused the first image for all instructions and scored **0.552**.
