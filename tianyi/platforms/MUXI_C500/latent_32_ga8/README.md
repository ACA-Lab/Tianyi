# Latent 32 GA-8 on MetaX C500

Latent 32 GA-8 is an unconditional diffusion model that generates 512 × 512 grayscale mammography-style images. C500 and A100 load the same FP32 weights, run 1,000 DDPM steps with the device's seeded generator, and scale the first channel of the decoded image to 8-bit grayscale. [UNet and scheduler on Hugging Face](https://huggingface.co/Likalto4/latent_32_ga-8/tree/564aed87c08832961cbcbaf2fb26e26ed3495753) · [SD 1.4 VAE on ModelScope](https://modelscope.cn/models/CompVis/stable-diffusion-v1-4)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the model files and writes samples to the mounted output directory.

```sh
bash tianyi/platforms/MUXI_C500/latent_32_ga8/run.sh --seed 42 --output-dir /outputs/synthetic
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) uses seeds 42 through 141 and scores the 100 generated images against a fixed set of 100 IMDB 2.0 reference images. The archived FID was 249.5843 on C500 and 256.7844 on A100.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model latent_32_ga8
```
