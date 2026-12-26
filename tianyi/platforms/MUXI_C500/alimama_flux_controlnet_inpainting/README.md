# Alimama FLUX.1-dev ControlNet Inpainting Beta on MetaX C500

This ControlNet edits a photograph from a text instruction. The A100 and C500 pipelines apply a white mask at the source resolution so the entire image can change. Inference runs in BF16 with 30 steps, guidance 3.5, true guidance 1 and ControlNet strength 1.

## Inference

[Build the shared image](../README.md#setup) from the repository root, set the render node for your card.

Example input · [castle.jpg](../../../models/alimama_flux_controlnet_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/alimama_flux_controlnet_inpainting/run.sh \
  --image /workspace/tianyi/models/alimama_flux_controlnet_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/watercolor.png
```

The first run fetches the [author's pipeline](https://github.com/alimama-creative/FLUX-Controlnet-Inpainting/tree/6ea5d92d82c47cc184f4eb545534226c92cb23da), [ControlNet](https://modelscope.cn/models/alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta) and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev). The output is a 1024 × 1024 PNG.

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model alimama_flux_controlnet_inpainting
```

On the [50-image ImgEdit subset](../../../../evaluation/imgedit/README.md), the normalized score was **0.490** on C500 and **0.494** on A100.
