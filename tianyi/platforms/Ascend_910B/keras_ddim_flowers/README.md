# Keras DDIM Flowers on Ascend 910B

The runner downloads the [Keras SavedModel](https://huggingface.co/keras-io/denoising-diffusion-implicit-models) and generates 64 × 64 flowers in 10 DDIM steps.

```sh
bash tianyi/platforms/Ascend_910B/keras_ddim_flowers/run.sh --seed 42 --output-dir /outputs/flowers
```

[Evaluate FID and KID](../../../../evaluation/inat_flowers/) against 100 iNaturalist photos.

```sh
python3 -m evaluation.inat_flowers.evaluate_ascend910b
```
