# InstantX Qwen Image ControlNet Inpainting

M000901 uses a BF16 Qwen Image base, the InstantX inpainting ControlNet and sequential CPU offload on one A100. [ControlNet](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Inpainting/tree/5387c47add7b3a9b1d6341b75a251d235408c670) · [Base](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/instantx_qwen_controlnet_inpaint/run.sh \
  --image /workspace/tianyi/models/instantx_qwen_controlnet_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model instantx_qwen_controlnet_inpaint
```

The ImgEdit inputs provide one source and instruction per edit. The archived workflow resized the RGB source to 512 × 512 with Lanczos and supplied an all-white RGB control mask, making the entire frame editable. It used 30 steps, true CFG 4, ControlNet scale 1, a one-space negative prompt, and CUDA seeds 42–91.

Run `M000901-edit-09` scored 50 edits with an ImgEdit Judge mean of **2.51/5 = 0.502**, including 17 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
