# Qwen Edit 2511 Unblur Upscale

The archived input is resized to 512 × 512, reduced to 256 × 256, filtered with a Gaussian blur of radius 2.5, then enlarged back to 512 × 512. The judge compares the 768 × 768 result with the unmodified source fixture. The adapter weight is 1. Sampling uses 16 steps, true CFG 4 and a single-space negative prompt.

Example input · [bench-blurred.png](bench-blurred.png)

```sh
bash tianyi/models/qwen_edit_2511_unblur_upscale/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_unblur_upscale/bench-blurred.png \
  --prompt 'Restore sharp edges and fine details on the bench.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_unblur_upscale
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Unblur-Upscale/tree/365faf9244e381bf5ac1a6d124eb2a1d1ed857ff)

Archived run `M001585-edit-08` generated and scored all 50 images. Its ImgEdit Judge mean was **3.39/5 (0.678)**. The 15 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
