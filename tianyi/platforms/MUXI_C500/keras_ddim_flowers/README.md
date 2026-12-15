# Keras DDIM Flowers on MetaX C500

This unconditional model generates 64 × 64 flower images from random noise.
The [Keras DDIM sampler](https://keras.io/examples/generative/ddim/) runs
ten steps with signal rates between 0.02 and 0.95.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. MACA TensorFlow loads the
[SavedModel](https://huggingface.co/keras-io/denoising-diffusion-implicit-models/tree/0fb75373d3b624e5872133cdf213eddd1ce05f80)
directly from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/keras_ddim_flowers/run.sh \
  --seed 42 --count 1 --output-dir /outputs/flowers
```

## Evaluation

The [iNaturalist evaluation](../../../../evaluation/inat_flowers/README.md)
compares 100 generated images with 100 flower photos. It measures FID and
KID against an external collection, separate from Oxford Flowers.

```sh
python3 -m evaluation.inat_flowers.evaluate_MUXIC500 --model keras_ddim_flowers
```
