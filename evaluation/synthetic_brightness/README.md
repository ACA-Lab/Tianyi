# Synthetic brightness conditioning

The benchmark generates 100 grayscale luminance ramps from Python seed 20261108. Each ramp has a random orientation and luminance range. Each image uses the same product-photo prompt and a seed from 42 to 141.

The evaluator converts each image to Rec. 709 luminance, pools both luminance maps into 16 × 16 grids and averages their spatial Pearson correlations over the 100 images. It also reports agreement in the brightness order of the four quadrants.

```sh
python3 -m evaluation.synthetic_brightness.evaluate
```

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/README.md#setup).
The evaluator prepares the maps, runs the model with CPU seeds 42–141,
20 UniPC steps, guidance 7 and ControlNet scale 1, then scores all 100 images.

```sh
python3 -m evaluation.synthetic_brightness.evaluate_MUXIC500
```
