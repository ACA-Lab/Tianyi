# GLM-Image editing on MLU590

[GLM-Image](https://huggingface.co/zai-org/GLM-Image) uses a vision-language model to plan an edit, then a diffusion model to render it. Both stages run in BF16 on one MLU590.

## Inference

The launcher downloads the checkpoint from Hugging Face. The [shared settings](../../../models/glm_image_edit/config.json) use 50 steps, guidance 1.5 and a 1024 × 1056 output.

Example input · [castle.jpg](../../../models/glm_image_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/glm_image_edit/run.sh \
  --image /workspace/tianyi/models/glm_image_edit/castle.jpg \
  --prompt 'Replace the background with an underground station.' \
  --seed 42 --output /outputs/edited.png
```

The VAE follows the source grid from the vision encoder. If generation stops before the grid is full, the runner retries that image with eager attention and the same seed.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model glm_image_edit
```

The command downloads [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) and runs the judge on MLU590. The paired run used 50 distinct source images and seeds 42–91. Scoring both sets with the same A100 judge gave normalized means of **0.694** for MLU590 and **0.700** for A100.
