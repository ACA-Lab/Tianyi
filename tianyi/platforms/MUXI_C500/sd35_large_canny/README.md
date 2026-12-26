# SD3.5 Large Canny ControlNet on MetaX C500

Canny ControlNet uses edges from a reference photo to guide the layout of a
new image. Request access to [SD3.5 Large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large)
and the [ControlNet weights](https://huggingface.co/stabilityai/stable-diffusion-3.5-controlnets).
Set `HF_TOKEN` for the first download and `MUXI_RENDER_DEVICE` for the allocated card.

## Generate an image

Example input · [bench.jpg](../../../models/sd35_large_canny/bench.jpg)

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/sd35_large_canny/run.sh \
  --image /workspace/tianyi/models/sd35_large_canny/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

The [shared settings](../../../models/sd35_large_canny/config.json) use a
512 × 512 reference, Canny thresholds 100 and 200, 30 Euler steps, CFG 3.5
and shift 3. The seed controls the denoising noise. The VAE samples the
conditioning latent separately, so repeated runs can differ.

## Evaluate on GenEval

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_canny
```

The [evaluator](../../../../evaluation/geneval/README.md) fetches the matched
COCO photos and scores 80 single-object and 20 two-object prompts. It gives
each category equal weight. The reference photos provide layout information.

The C500 run scored 0.725 overall, with 72/80 single-object and 11/20
two-object prompts correct. The A100 reference scored 0.69375.
