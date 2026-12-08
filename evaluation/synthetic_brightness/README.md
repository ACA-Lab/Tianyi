# Synthetic brightness conditioning

The benchmark generates 100 grayscale luminance ramps from Python seed 20261108. Each ramp has a random orientation and luminance range. Both platforms use the same product-photo prompt and CUDA seeds 42–141.

The evaluator converts each image to Rec. 709 luminance, pools both luminance maps into 16 × 16 grids and averages their spatial Pearson correlations over the 100 images. It also reports agreement in the brightness order of the four quadrants.

```sh
python3 -m evaluation.synthetic_brightness.evaluate
```

On C500, set `MUXI_RENDER_DEVICE` and run with the shared C500 image.

```sh
python3 -m evaluation.synthetic_brightness.evaluate_MUXIC500
```
