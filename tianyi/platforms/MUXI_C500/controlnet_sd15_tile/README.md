# ControlNet 1.1 Tile on MetaX C500

[ControlNet Tile](https://huggingface.co/lllyasviel/control_v11f1e_sd15_tile)
guides Stable Diffusion 1.5 with the source image to restore detail. The
[A100 implementation](../../../models/controlnet_sd15_tile/README.md) and
C500 feed the same Lanczos-resized RGB image to both inputs. The shorter
edge is 1024 pixels and each dimension is rounded to a multiple of 64.
C500 uses PyTorch SDPA with FP16 weights, 32 PNDM steps, guidance 7.5
and ControlNet scale 1.0.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the
shared image and select a card. The first run fetches the adapter and configuration from
Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [castle.jpg](../../../models/controlnet_sd15_tile/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_tile/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_tile/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

Run the [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) on all
50 image and instruction pairs.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model controlnet_sd15_tile
```
