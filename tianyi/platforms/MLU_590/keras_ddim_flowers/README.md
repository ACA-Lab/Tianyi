# Keras DDIM Flowers on MLU590

This SavedModel generates unconditional 64 × 64 flower images. The
runner exports the graph and samples TensorFlow Philox noise on the
CPU, then runs the ten FP32 DDIM steps on MLU590.
[Author example](https://keras.io/examples/generative/ddim/)
· [SavedModel](https://huggingface.co/keras-io/denoising-diffusion-implicit-models/tree/0fb75373d3b624e5872133cdf213eddd1ce05f80)

```bash
bash tianyi/platforms/MLU_590/keras_ddim_flowers/run.sh \
  --seed 42 --count 4 --output-dir /outputs/flowers
```

The evaluator compares 100 fixed seeds with 100 iNaturalist flower
photographs and reports exploratory Clean-FID FID and KID.
[Reference sources and credits](../../../../evaluation/inaturalist_flowers/references.csv)

```bash
python3 evaluation/inaturalist_flowers/evaluate_MLU590.py --model keras_ddim_flowers
```
