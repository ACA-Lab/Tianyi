# Qwen Edit 2511 Hyper-Realistic Portrait on MLU590

[Hyper-Realistic Portrait](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Hyper-Realistic-Portrait) is a LoRA for [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511). It turns a face in a source image into a realistic portrait. The runner downloads both checkpoints from Hugging Face and moves each layer to the MLU590 for BF16 inference. The VAE rounds each 3D convolution to BF16 before adding the bias.

## Inference

The [A100 preprocessing code](../../../models/qwen_edit_2511_hyper_realistic_portrait/infer.py) resizes it to 512 × 512 RGB and adds `Transform into a hyper-realistic face portrait` before your instruction. Both platforms use LoRA weight 1, 16 steps and true CFG 4.

Example input · [portrait.jpg](../../../models/qwen_edit_2511_hyper_realistic_portrait/portrait.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_2511_hyper_realistic_portrait/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_hyper_realistic_portrait/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/portrait.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_hyper_realistic_portrait
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 images and seeds 42–91. The evaluator prints the scoring command for the A100 host. Share the output directory with that host or copy it there. The same A100 judge scores both sets of edits against the original instructions.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/qwen_edit_2511_hyper_realistic_portrait/imgedit50-mlu590" \
  scripts/run_a100.sh a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
```
