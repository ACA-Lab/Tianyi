# GLM-Image editing

Edit one image with the [GLM-Image checkpoint](https://huggingface.co/zai-org/GLM-Image/tree/2c433cc0cbc293bde2ac8ca9624f279b5d23fcf4). The A100 run used BF16, 1024 × 1056 output, 50 steps and guidance 1.5. [Generation settings](config.json)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/glm_image_edit/run.sh --image /workspace/tianyi/models/glm_image_edit/castle.jpg --prompt 'Replace the background with an underground station.' --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/imgedit/evaluate.py --model glm_image_edit
```

The archived 50-image Judge mean was **2.15/5**, normalized to **0.430**. The score records retain 10 Judge score-order violations.
