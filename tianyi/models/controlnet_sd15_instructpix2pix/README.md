# ControlNet 1.1 InstructPix2Pix

The A100 pipeline loads the SD 1.5 EMA-only checkpoint in FP16 and offloads it to CPU between components. Each RGB fixture is resized to 512 × 512. The RGB source conditions the ControlNet at scale 1.0. The UniPCMultistepScheduler uses 30 steps, guidance 7.5 and each fixture’s CPU seed. [ControlNet revision](https://huggingface.co/lllyasviel/control_v11e_sd15_ip2p/tree/1fed6ebb905c61929a60514830eb05b039969d6d) · [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318) · [Pipeline configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/controlnet_sd15_instructpix2pix/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_instructpix2pix/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model controlnet_sd15_instructpix2pix
```

Archived run `M001165-edit-03` generated and scored all 50 images. Its ImgEdit Judge mean was **2.43/5 (0.486)**. The 6 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
