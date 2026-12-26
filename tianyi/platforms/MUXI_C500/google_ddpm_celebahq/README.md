# Google DDPM CelebA-HQ on MetaX C500

Google's unconditional DDPM generates 256 × 256 face images. Both platforms load the same published FP32 checkpoint and use 1,000 DDPM steps with one image per seeded accelerator generator. [Published checkpoint](https://huggingface.co/google/ddpm-celebahq-256/tree/cd5c944777ea2668051904ead6cc120739b86c4d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/google_ddpm_celebahq/run.sh --seed 42 --count 1 --output-dir /outputs/celebahq
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) uses 100 generated images from seeds 42 through 141. It compares their Inception features with the published statistics for 70,000 FFHQ images. Both platforms score on the accelerator with batches of 16. The archived FID was 168.2012 on C500 and 168.8603 on A100. [FFHQ reference statistics](https://www.cs.cmu.edu/~clean-fid/stats/ffhq_clean_trainval70k_256.npz)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_celebahq
```
