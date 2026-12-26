# Raulc FLUX OpenPose ControlNet on MLU590

[Raulc's ControlNet](https://huggingface.co/raulc0399/flux_dev_openpose_controlnet/tree/247c1aafeed66b65ef2c12657f6da41694286f7a) guides FLUX.1-dev with a pose map. The [XLabs sampler](https://github.com/XLabs-AI/x-flux/tree/47495425dbed499be1e8e5a6e52628b07349cba2) uses BF16 for denoising and FP32 for the autoencoder. The launcher downloads the ControlNet from Hugging Face and the [text encoders](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and [FLUX.1-dev weights](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev) from ModelScope.

## Inference

The initial noise uses the shared A100 sine table. For an empty cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and copy `tianyi/a100-sincos` into the MLU host's `HF_HOME`.

From the repository root, pass a skeleton image and a prompt. The sampler uses 20 steps at 512 × 512, guidance 4 and ControlNet weight 0.9. Classifier-free guidance starts at the third step with scale 4.

Example input · [pose.png](../../../models/raulc_flux_openpose/pose.png)

```bash
bash tianyi/platforms/MLU_590/raulc_flux_openpose/run.sh \
  --image /workspace/tianyi/models/raulc_flux_openpose/pose.png \
  --prompt 'A full-body photo of a person standing with arms slightly out' \
  --seed 42 --output /outputs/pose.png
```

## Evaluation

```bash
python3 evaluation/coco_openpose/evaluate_MLU590.py --model raulc_flux_openpose
```

The [COCO val2014 benchmark](../../../../evaluation/coco_openpose) renders 100 poses from the original keypoint annotations and generates one image per pose with seeds 42–141. Detectron2 scores the closest person on CPU. Missed detections count as zero. Mean object keypoint similarity was **0.099476** on MLU590 and **0.101065** on A100.
