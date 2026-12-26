# Qwen Edit 2509 Photous on MLU590

[Photous](https://huggingface.co/joyfox/Qwen-Image-Edit-2509-photous) is a LoRA for editing an image with a text instruction. The [shared pipeline](../../../models/qwen_edit_lora.py) reads the original RGB image and applies the adapter at weight 1. The MLU590 keeps the BF16 pipeline on one card. A seeded CPU generator supplies the initial noise.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from the repository root. The first run downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the adapter from Hugging Face.

Example input · [portrait.jpg](../../../models/qwen_edit_2509_photous/portrait.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen_edit_2509_photous/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2509_photous/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/photous.png
```

The [sampling settings](../../../models/qwen_edit_2509_photous/config.json) use 40 steps and true CFG 4 for a 1024 × 1024 output.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2509_photous
```

[ImgEdit](../../../../evaluation/imgedit/README.md) pairs 50 source images with editing instructions and scores one result per pair. The normalized mean was 0.762 on MLU590 and 0.760 on A100.
