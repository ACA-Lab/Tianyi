# TryOffAnyone on MetaX C500

[TryOffAnyone](https://github.com/ixarchakos/try-off-anyone) extracts a
flat view of a garment from a photograph of someone wearing it. A mask
selects the garment. The [A100 pipeline](../../../models/tryoffanyone/infer.py)
runs in BF16 at 384 × 512 with 50 DDIM steps and guidance scale 2.5.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher
downloads the [TryOffAnyone weights](https://huggingface.co/ixarchakos/tryOffAnyone),
inpainting model, VAE and background segmenter from Hugging Face.

Run from the
repository root to save the extracted garment as `outputs/garment.png`.

Example inputs · [avatar.png](../../../models/tryoffanyone/avatar.png) · [avatar-garment-mask.png](../../../models/tryoffanyone/avatar-garment-mask.png)

```sh
bash tianyi/platforms/MUXI_C500/tryoffanyone/run.sh \
  --image /workspace/tianyi/models/tryoffanyone/avatar.png \
  --mask /workspace/tianyi/models/tryoffanyone/avatar-garment-mask.png \
  --output /outputs/garment.png
```

## Evaluation

The [VITON-HD evaluation](../../../../evaluation/tryoffanyone/README.md)
runs 50 examples. ImgEdit Judge compares each extracted garment with the
corresponding product photograph.

```sh
python3 -m evaluation.tryoffanyone.evaluate_MUXIC500 --model tryoffanyone
```
