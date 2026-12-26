# Qwen Edit 2511 Ultra-Realistic Portrait on MLU590

[URP_20](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Ultra-Realistic-Portrait) is a portrait LoRA for [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511). The first run downloads both from Hugging Face. The model runs in BF16 on one MLU590, moving layers from host memory as needed.

## Inference

The [A100 entry](../../../models/qwen_edit_2511_ultra_realistic_portrait/infer.py) resizes the RGB image to 512 × 512 and adds `ultra-realistic portrait` before your instruction. Both platforms use 16 steps and true CFG 4. On MLU590 the VAE adds the bias after each 3D convolution to match A100 rounding.

Example input · [portrait.jpg](../../../models/qwen_edit_2511_ultra_realistic_portrait/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_2511_ultra_realistic_portrait/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_ultra_realistic_portrait/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits and CPU seeds 42–91. The judge receives the original instruction without the portrait prefix. The A100 judge scored the MLU590 images **3.36/5** and the A100 images **3.31/5**.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_ultra_realistic_portrait
```
