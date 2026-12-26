# DDPO Aesthetic CelebA-HQ on MetaX C500

This unconditional diffusion model generates 256 × 256 face images. C500 and A100 use the same FP16 U-Net and DDPM scheduler, with 50 steps and one image per seeded CPU generator. [Published checkpoint](https://huggingface.co/alkzar90/ddpo-aesthetic-celebahq-256/tree/2081566eda96977658627ecf1cc56985db04966b)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/ddpo_aesthetic_celebahq/run.sh --seed 42 --count 1 --output-dir /outputs/ddpo-faces
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) uses seeds 42 through 141 and compares the 100 generated images with the published 70,000-image FFHQ statistics. Both platforms score on the accelerator with batches of 16. The archived FID was 282.0641 on C500 and 281.9726 on A100. [FFHQ reference statistics](https://www.cs.cmu.edu/~clean-fid/stats/ffhq_clean_trainval70k_256.npz)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ddpo_aesthetic_celebahq
```
