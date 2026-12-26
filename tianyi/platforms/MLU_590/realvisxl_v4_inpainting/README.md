# RealVisXL V4.0 Inpainting on MLU590

[RealVisXL V4.0 Inpainting](https://huggingface.co/OzzyGT/RealVisXL_V4.0_inpainting/tree/d96a5d31bda33a1295cac59cae975b5ac4875339) is an SDXL model for editing masked regions. The [A100 example](../../../models/realvisxl_v4_inpainting/README.md) uses a white mask over the entire 768 × 768 image. At strength 0.9999, the Euler scheduler uses 24 of the 25 steps with guidance 7.

## Inference

Run from the repository root in the shared MLU590 image. Diffusers downloads the FP16 weights from Hugging Face. The two VAE samples and the diffusion noise use the [shared A100 tables](../chronoedit_14b/README.md#inference).

Example input · [castle.jpg](../../../models/realvisxl_v4_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/realvisxl_v4_inpainting/run.sh \
  --image /workspace/tianyi/models/realvisxl_v4_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/realvisxl_v4_inpainting/clay.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits with seeds 42–91. The normalized judge mean was **0.498** on MLU590 and **0.510** on A100.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model realvisxl_v4_inpainting
```
