# LaikaDream v1 on MetaX C500

LaikaDream v1 generates 128 × 128 dog images from seeded latent noise. Both platforms run the author's FP32 generator and download the same [published weights](https://huggingface.co/laikastudio/laikadream-v1/tree/9716a4fc4b3b02e1b7f7616ec43c0bbdf5836e6c).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/laikadream_v1/run.sh \
  --seed 42 --output-dir /outputs/laikadream_v1
```

The [distribution evaluation](../../../../evaluation/laikadream_distribution/README.md) compares 100 generated images with 35 Wikimedia Commons dog crops.

```sh
python3 -m evaluation.laikadream_distribution.evaluate_MUXIC500
```
