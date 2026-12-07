# Volodymyr Butterfly DDPM on MetaX C500

The [published DDPM](https://huggingface.co/Volodymyr/diffusion-on-pokemon-subset) generates 64 × 64 butterfly images. Both platforms use the same FP32 checkpoint, 1,000 denoising steps and batches of four for evaluation.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/volodymyr_butterfly_ddpm/run.sh --seed 42 --count 4 --output-dir /outputs/volodymyr_butterfly_ddpm
```

The [evaluation](../../../../evaluation/inat_butterfly/README.md) compares 100 outputs from seeds 42–141 with 100 public iNaturalist butterfly photos. It reports KID and FID based on the same ImageNet Inception-v3 features on both platforms.

```sh
python3 -m evaluation.inat_butterfly.evaluate_MUXIC500
```
