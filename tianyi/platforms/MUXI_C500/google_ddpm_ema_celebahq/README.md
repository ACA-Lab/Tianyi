# Google EMA DDPM CelebA-HQ on MetaX C500

This unconditional DDPM uses Google's EMA checkpoint to generate 256 × 256 face images. C500 and A100 use the same published FP32 weights and DDPM scheduler, with 1,000 steps and one image per seeded accelerator generator. [Published checkpoint](https://huggingface.co/google/ddpm-ema-celebahq-256/tree/4cb6117472e6e4f45c5afe606b101858c27c3802)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/google_ddpm_ema_celebahq/run.sh --seed 42 --count 1 --output-dir /outputs/ema-celebahq
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) uses seeds 42 through 141 and compares the Inception features of the 100 outputs with the published 70,000-image FFHQ statistics. Both platforms score on the accelerator with batches of 16. The archived FID was 156.8843 on C500 and 158.9097 on A100. [FFHQ reference statistics](https://www.cs.cmu.edu/~clean-fid/stats/ffhq_clean_trainval70k_256.npz)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_ema_celebahq
```
