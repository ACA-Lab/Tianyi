# Child drawing distribution

Forza-ia (M000663) generates 100 images with seeds 42–141. The reference set contains 100 public drawings across 42 categories. The fixture preserves the archived sample order and each original file hash.

```bash
scripts/run_a100.sh a100-cu124-py310 python -m evaluation.child_drawing_hog.evaluate \
  --output runs/forza-ia
```

The script downloads the pinned reference images and writes the scores to `metrics.json`. Pass `--predictions` to score existing `000.png` through `099.png`. The archived generation used three A100s, with one card per image.

HOG-feature Fréchet distance was 283.923748. The cubic-kernel distance was 1.919416, with a 1,000-resample bootstrap mean of 2.070415 and standard deviation of 0.239477. These scores compare drawing distributions in terms of grayscale, gradients and layout.

Data by the Visual Learning Lab, UC San Diego. Long et al. (2024), *Parallel developmental changes in children's production and recognition of line drawings of visual concepts*. [Paper](https://doi.org/10.1038/s41467-023-44529-9) · [Source drawings](https://osf.io/qymjr/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [Drawing Explorer](https://github.com/vislearnlab/drawing-explorer)

## MetaX C500

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The same 100 samples and scoring settings write `metrics.json` under
`outputs/forza_ia/muxic500/`. Pass `--score-only` to evaluate the existing
`generated/` images on CPU. The archived C500 scores were **283.914573** FID
and **1.919516** KID.

```sh
python3 -m evaluation.child_drawing_hog.evaluate_MUXIC500
```
