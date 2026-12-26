# FastGAN Few-Shot Painting on MetaX C500

HugGAN’s FastGAN generates 1024 × 1024 paintings from Gaussian noise. The C500 launcher reuses A100’s FP32 generator with a batch of one and downloads the same [public weights](https://huggingface.co/huggan/fastgan-few-shot-painting) from Hugging Face.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/fastgan_painting/run.sh --seed 42 --output-dir /outputs/fastgan_painting
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 outputs from seeds 42–141 with 1,000 frozen WikiArt images. Both image sets are resized to 256 × 256 with Lanczos. The archived FID was 230.5721 on C500 and 232.0704 on A100. [WikiArt snapshot](https://huggingface.co/datasets/huggan/wikiart/tree/d559852d2b232e0fcf195e775866964f0564f2b5)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model fastgan_painting
```
