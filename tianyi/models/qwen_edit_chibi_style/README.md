# Qwen Edit 2509 Chibi Style

The input is center-cropped and resampled to 512 × 512 with Lanczos. Inference prepends `3D Chibi Style` and a space to the instruction. The judge reads the original instruction. Outputs are requested at 1024 × 1024. The adapter weight is 1. Sampling uses 25 steps and true CFG 5.

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_edit_chibi_style/run.sh \
  --image /workspace/tianyi/models/qwen_edit_chibi_style/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_chibi_style
```

The single-A100 run used BF16 weights, sequential CPU offload and a CUDA generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/rsshekhawat/Qwen-Edit-3DChibi-LoRA/tree/1fe8c8cf86e33a8f50e3a4abc9baf27dcb123a65)

Archived run `M001752-edit-07` generated and scored all 50 images. Its ImgEdit Judge mean was **2.75/5 (0.55)**. The 6 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
