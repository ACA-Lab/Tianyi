# Qwen Image Edit 2511 on MLU590

Qwen Image Edit 2511 edits a photo from a text instruction. The BF16
pipeline runs one layer at a time on the MLU. Its VAE adds the bias
after each 3D convolution to match the rounding observed on A100.

## Inference

Run from the repository root to
download the [model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9).
Both platforms use a CPU generator and the [same configuration](../../../models/qwen_image_edit_2511/config.json)
with 40 steps, true CFG 4.0, guidance 1.0 and a single space as the
negative prompt.

Example input · [castle.jpg](../../../models/qwen_image_edit_2511/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen_image_edit_2511/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2511/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/qwen_image_edit_2511/sunset.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_image_edit_2511
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored all 50
edits. The mean was **3.95/5 (0.790)** on MLU590 and **3.77/5 (0.754)**
on A100.
