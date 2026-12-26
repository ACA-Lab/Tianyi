# FastGAN Few-Shot Universe on MetaX C500

FastGAN Few-Shot Universe generates 1024 × 1024 astronomy images from Gaussian noise. C500 and A100 load the same published FP32 generator and draw one 256-channel latent on the accelerator for each seed. [Published checkpoint](https://huggingface.co/huggan/fastgan-few-shot-universe/tree/803e4d48ccece45a699d04bed973fdca992e3e40)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/fastgan_universe/run.sh --seed 42 --count 1 --output-dir /outputs/universe
```

The [NASA universe evaluation](../../../../evaluation/nasa_universe/README.md) compares 100 images generated with seeds 42 through 141 with 45 NASA and JPL observations. Both platforms extract Clean-FID features on the CPU with batches of 8. The archived KID was 0.0864568 on C500 and 0.0855912 on A100. [Reference photos and credits](../../../../evaluation/nasa_universe/references.json)

```sh
python3 -m evaluation.nasa_universe.evaluate_MUXIC500
```
