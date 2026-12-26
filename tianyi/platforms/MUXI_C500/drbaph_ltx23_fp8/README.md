# Drbaph LTX-2.3 FP8 on MetaX C500

[Drbaph LTX-2.3 FP8](https://huggingface.co/drbaph/LTX-2.3-FP8) (M000527) animates a reference image and generates synchronized audio. The [A100 workflow](../../../models/drbaph_ltx23_fp8/workflow.json) uses eight Euler steps with the requested seed, doubles the latent resolution, then refines it for three steps with seed 42. Both stages use CFG 1 and the distilled LoRA at strength 0.5.

## Inference

Use the shared C500 image and place a photo at `outputs/bear.jpg`. Run from the repository root. The first run downloads the [checkpoint, LoRA, upscaler and text encoder](../../../models/drbaph_ltx23_fp8/config.json) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/drbaph_ltx23_fp8/run.sh \
  --image /outputs/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The video contains 121 frames at 1280 × 704 and 25 fps.

## Evaluation

Run [VBench I2V](../../../../evaluation/vbench_i2v/README.md) to generate 15 clips and report the mean across ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model drbaph_ltx23_fp8
```
