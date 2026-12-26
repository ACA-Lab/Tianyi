# TryOffAnyone on MLU590

[TryOffAnyone](https://github.com/ixarchakos/try-off-anyone/tree/e3c78b529f659106d37b66237bc5acd9832206a9) extracts a garment from a photograph of a person and an aligned clothing mask. It runs 50 DDIM steps in BF16 at 384 × 512 with guidance 2.5. RMBG-1.4 then places the garment on a white background.

## Inference

Use the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the [attention weights](https://huggingface.co/ixarchakos/tryOffAnyone), SD 1.5 inpainting model, VAE and RMBG from Hugging Face. The revisions are pinned in [infer.py](infer.py).

Use a mask aligned pixel for pixel with the photo.

Example inputs · [avatar.png](../../../models/tryoffanyone/avatar.png) · [avatar-garment-mask.png](../../../models/tryoffanyone/avatar-garment-mask.png)

```sh
bash tianyi/platforms/MLU_590/tryoffanyone/run.sh \
  --image /workspace/tianyi/models/tryoffanyone/avatar.png \
  --mask /workspace/tianyi/models/tryoffanyone/avatar-garment-mask.png --seed 42 \
  --output /outputs/garment.png
```

## Evaluation

```sh
python3 evaluation/tryoffanyone/evaluate_MLU590.py --model tryoffanyone
```

The benchmark downloads 50 [VITON-HD](https://github.com/shadow2496/VITON-HD) examples and the author's masks. Generation uses seeds 42–91. Only ImgEdit Judge sees the paired product photo. The normalized score was 0.770 on MLU590 and 0.748 on A100.
