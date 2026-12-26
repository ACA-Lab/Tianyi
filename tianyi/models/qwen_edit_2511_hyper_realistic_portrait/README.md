# Qwen Edit 2511 Hyper-Realistic Portrait

The model receives a 512 × 512 RGB resize of the fixture. Inference prepends `Transform into a hyper-realistic face portrait` and a space to each request. The judge reads the original instruction. The adapter weight is 1. Sampling uses 16 steps, true CFG 4 and a single-space negative prompt.

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_edit_2511_hyper_realistic_portrait/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_hyper_realistic_portrait/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_hyper_realistic_portrait
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Hyper-Realistic-Portrait/tree/bdac42896d98c846751e8f8df018154318790fee)

Archived run `M001581-edit-31` generated and scored all 50 images. Its ImgEdit Judge mean was **2.30/5 (0.46)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
