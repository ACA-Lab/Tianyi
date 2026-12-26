# GI FastGAN on MetaX C500

GI FastGAN generates synthetic 256 × 256 RGB endoscopy images. It saves the generator's fourth channel as a separate grayscale image in the adjacent `_masks` directory. The launcher downloads the [author's generator and weights](https://huggingface.co/deepsynthbody/deepfake_gi_fastGAN).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/gi_fastgan/run.sh \
  --seed 42 --output-dir /outputs/gi_fastgan
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) scores 100 generated RGB images against 29 CVC-ClinicDB frames, one from each sampled sequence. Both platforms use FP32 generation with seeds 42–141.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model gi_fastgan
```
