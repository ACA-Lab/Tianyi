# ControlNet 1.1 Tile for SD 1.5

The single A100 run used the original ControlNet tile weights and SD 1.5 EMA-only checkpoint. The loader takes the CLIP weights from that checkpoint and converts them to FP16. Its tokenizer and CLIP configuration match the archived metadata. The loaded pipeline uses the SD 1.5 PNDM scheduler and xFormers attention. [ControlNet](https://huggingface.co/lllyasviel/control_v11f1e_sd15_tile/tree/3f877705c37010b7221c3d10743307d6b5b6efac) · [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=1da7e88f8131250f694a8cbeaf0999d34c580318)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/controlnet_sd15_tile/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_tile/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model controlnet_sd15_tile
```

Each RGB source is scaled to a 1024-pixel shorter edge, with both dimensions rounded to the nearest multiple of 64. The same Lanczos-resized image feeds the initial latent and ControlNet input. Each request uses the original instruction, the fixture’s CPU seed, 32 steps, guidance 7.5, strength 1 and ControlNet scale 1. [Community pipeline](https://github.com/huggingface/diffusers/blob/d791c5c024014784df4a8dac2601e19fb4d300fc/examples/community/stable_diffusion_controlnet_img2img.py)

Run `M001167-edit-09` scored all 50 edits. The ImgEdit Judge mean was **2.66/5 (0.532)**. Thirteen responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
