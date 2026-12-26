# ControlNet 1.1 Inpaint

The A100 pipeline loads the SD 1.5 EMA-only checkpoint in FP16 and offloads it to CPU between components. Each RGB fixture is resized to 512 × 512. The archived full-canvas mask covers every pixel. The control tensor marks the whole canvas as masked with −1. The call uses conditioning scale 0.5, strength 1 and DDIM eta 1. The DDIMScheduler uses 20 steps, guidance 7.5 and each fixture’s CPU seed. [ControlNet revision](https://huggingface.co/lllyasviel/control_v11p_sd15_inpaint/tree/c96e03a807e64135568ba8aecb66b3a306ec73bd) · [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318) · [Pipeline configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/controlnet_sd15_inpaint/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model controlnet_sd15_inpaint
```

Archived run `M001170-edit-10` generated and scored all 50 images. Its ImgEdit Judge mean was **2.25/5 (0.45)**. The 8 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
