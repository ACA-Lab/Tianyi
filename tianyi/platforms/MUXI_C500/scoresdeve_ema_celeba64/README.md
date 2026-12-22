# Score SDE VE EMA CelebA 64 on MetaX C500

This unconditional model generates 64 × 64 portraits. It loads the author's FP32 U-Net, pipeline and variance-exploding scheduler. Both platforms run 1,000 steps with one seeded CPU generator per image. [Author code and checkpoint](https://huggingface.co/eurecom-ds/scoresdeve-ema-celeba-64/tree/a3a1dc5571d1768963e14490a3f09b6fe0bb6335)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/scoresdeve_ema_celeba64/run.sh --seed 42 --output-dir /outputs/celeba64
```

The [CelebA evaluation](../../../../evaluation/celeba_kid/README.md) compares 100 generations from seeds 42–141 with all 19,962 test PNGs. Both platforms extract Clean-FID features on the accelerator with batches of 32 and use KID seed 42. The archived KID was 0.021282 on C500 and 0.021342 on A100.

```sh
python3 -m evaluation.celeba_kid.evaluate_MUXIC500 --model scoresdeve_ema_celeba64
```
