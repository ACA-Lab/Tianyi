# Joyfox Qwen Image Edit 2511 Upscale2K

The Joyfox Upscale2K release supplies the same LoRA bytes as the StarsFriday release used for the A100 generation. Both use the same Qwen 2511 base. The runner uses the original Qwen Image Edit pipeline, BF16, sequential CPU offload, 50 steps, true CFG 4, a single-space negative prompt and a CPU seed. All 50 benchmark outputs measured 1024 × 1024. [Joyfox release](https://huggingface.co/joyfox/Qwen-Image-Edit-2511-Upscale2K/tree/f01d5271256b718321d5441e02615814550122e3) · [Scored ModelScope release](https://modelscope.cn/models/joyfox/Qwen-Image-Edit-2511-Upscale2K/files?Revision=9a0f3a8f412e325327e80d4ea8fecde0406c1b7e) · [Source generation](../qwen_edit_2511_upscale_2k/README.md)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/joyfox_qwen_edit_2511_upscale_2k/run.sh \
  --image /workspace/tianyi/models/joyfox_qwen_edit_2511_upscale_2k/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model joyfox_qwen_edit_2511_upscale_2k
```

In the archive, `M000969-edit-01` reused the 50 images and Judge responses from `M001955-edit-09` after verifying the adapter, base and author code. The shared outputs give an ImgEdit Judge mean of **1.85/5 (0.370)**. All four responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
