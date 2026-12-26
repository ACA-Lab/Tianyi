# Boogu Image 0.1 Edit

Edit an image using the [Boogu Image 0.1 Edit checkpoint](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit/tree/0cce2581de53bfdb5d67aa438e39c3d6e7556808). The A100 run used BF16 with model CPU offload, 50 sampling steps and text guidance 4.0. Output size follows the reference image. [Generation settings](config.json)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/boogu_image_01_edit/run.sh --image /workspace/tianyi/models/boogu_image_01_edit/castle.jpg --prompt 'Turn this image into a watercolor painting.' --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/imgedit/evaluate.py --model boogu_image_01_edit
```

The normalized ImgEdit Judge mean was **0.794** with 50 distinct source images. The earlier run `M000255-edit-20` reused the first image for all instructions and scored **0.526**.
