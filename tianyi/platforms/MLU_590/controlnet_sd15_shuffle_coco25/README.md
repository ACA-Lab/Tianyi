# ControlNet 1.1 Shuffle on MLU590

[ControlNet 1.1 Shuffle](https://huggingface.co/lllyasviel/control_v11e_sd15_shuffle/tree/8cf275970f984acf5cc0fdfa537db8be098936a3) uses a shuffled image to guide color and texture while the prompt sets the scene.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

Example input · [bench.jpg](../../../models/controlnet_sd15_shuffle_coco25/bench.jpg)

```bash
tianyi/platforms/MLU_590/controlnet_sd15_shuffle_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_shuffle_coco25/bench.jpg \
  --prompt 'An oil painting of a park bench.' \
  --seed 42 --output /outputs/controlnet_sd15_shuffle_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It shuffles each photo with the sampling seed and compares 32-bin RGB histograms using the Bhattacharyya coefficient.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_shuffle_coco25
```

The recorded means were **0.94229** on MLU590 and **0.95182** on A100.
See `outputs/controlnet_sd15_shuffle_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
