# DiGIT

Use one subdirectory per ImageFolder class. The runner downloads [DiGIT](https://huggingface.co/DAMO-NLP-SG/DiGIT), [VQGAN](https://huggingface.co/zideliu/vqgan) and [DINOv2](https://github.com/facebookresearch/dinov2) on first use.

```bash
tianyi/platforms/Ascend_910B/digit/run.sh --input-dir /workspace/tianyi/models/digit/digit --output-dir /outputs/generated
```

For FID and KID, the evaluator downloads [ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2) and uses one input and one separate reference per class.

```bash
python3 -m evaluation.digit_imagenetv2.evaluate_ascend910b
```
