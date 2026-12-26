# GLM-Image editing

Edit one image with the [GLM-Image checkpoint](https://huggingface.co/zai-org/GLM-Image/tree/2c433cc0cbc293bde2ac8ca9624f279b5d23fcf4). The A100 run used BF16, 1024 × 1056 output, 50 steps and guidance 1.5. [Generation settings](config.json)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/glm_image_edit/run.sh --image /workspace/tianyi/models/glm_image_edit/castle.jpg --prompt 'Replace the background with an underground station.' --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/imgedit/evaluate.py --model glm_image_edit
```

The VAE uses the source grid from the vision encoder. This adjusts six source sizes in the 50-image ImgEdit set. With a distinct source per instruction the normalized Judge mean was **0.700**. The earlier run `M002328-edit-08` reused the first source image and scored **0.430**.
