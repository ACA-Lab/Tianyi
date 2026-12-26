# SDXL 1.0 Inpainting 0.1 on MLU590

[SDXL Inpainting](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) edits an image inside a mask. ImgEdit provides an image and an instruction without a region mask, so the [A100 runner](../../../models/sdxl_inpainting_0_1/README.md) and MLU590 runner use a white mask over the full 1024 × 1024 canvas.

## Inference

The shared image downloads the FP16 weights from Hugging Face. The [A100 math tables](../../../../scripts/build_mlu590_sincos.py) in `$HF_HOME/tianyi/a100-sincos` reproduce the three noise draws for each seed.

Example input · [castle.jpg](../../../models/sdxl_inpainting_0_1/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sdxl_inpainting_0_1/run.sh \
  --image /workspace/tianyi/models/sdxl_inpainting_0_1/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

The [sampling settings](../../../models/sdxl_inpainting_0_1/config.json) use 20 Euler steps, guidance 8 and strength 0.99.

## Evaluation

Generate the 50 [ImgEdit](../../../../evaluation/imgedit/README.md) edits on MLU590.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model sdxl_inpainting_0_1
```

Share the output directory with the A100 host or copy it there. Run the command printed by the evaluator on that host.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/sdxl_inpainting_0_1/imgedit50-mlu590" \
  scripts/run_a100.sh a100-cu124-imgedit-eval python -m evaluation.imgedit._judge
```

The same A100 judge scored the A100 edits at 0.452 and the MLU590 edits at 0.470.
