# Stable Zero123

[Stable Zero123](https://huggingface.co/stabilityai/stable-zero123) renders a
new view from one image. The inference entry downloads the Stability AI
checkpoint from Hugging Face and the original OpenAI CLIP ViT-L/14 weights.

## Inference

Keep the input under the repository so the container can read it.
Azimuth and elevation are in degrees.

Example input · [mug.png](../../../models/stable_zero123/mug.png)

```bash
bash tianyi/platforms/MLU_590/stable_zero123/run.sh \
  --image /workspace/tianyi/models/stable_zero123/mug.png \
  --azimuth 90 --output /outputs/view.png
```

## Evaluation

```bash
python3 evaluation/gso_zero123/evaluate_MLU590.py --model stable_zero123
```

The evaluator downloads the registered GSO renderings and scores four calibrated
views of each of ten objects. It reports PSNR and global SSIM.
