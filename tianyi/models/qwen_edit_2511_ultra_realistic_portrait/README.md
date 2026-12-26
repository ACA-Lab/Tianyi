# Qwen Edit 2511 Ultra-Realistic Portrait

The model receives a 512 × 512 RGB resize of the fixture. Inference prepends `ultra-realistic portrait` and a space to each request. The judge reads the original instruction. The adapter weight is 1. Sampling uses 16 steps, true CFG 4 and a single-space negative prompt.

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_edit_2511_ultra_realistic_portrait/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_ultra_realistic_portrait/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_ultra_realistic_portrait
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Ultra-Realistic-Portrait/tree/78ae4115a70bd234799747675f096be3c58f0c87)

Archived run `M001584-edit-23` generated and scored all 50 images. Its ImgEdit Judge mean was **3.31/5 (0.662)**. The 17 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
