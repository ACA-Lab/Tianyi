# NCSN++ FFHQ 1024 on MetaX C500

Google's [NCSN++ checkpoint](https://huggingface.co/google/ncsnpp-ffhq-1024/tree/9f964ad575b55e4d29a4fa5fe6b6e6f51955a0f0) generates 1024 × 1024 portraits from noise. C500 uses the A100 sampler with 2,000 Score SDE VE steps in FP32 and a separate CPU seed for each image.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ncsnpp_ffhq_1024/run.sh --seed 42 --output-dir /outputs/ffhq
```

## Evaluation

[Clean-FID](../../../../evaluation/clean_fid/README.md) compares 100 images from seeds 42–141 with [96 Wikimedia Commons portraits](../../../../evaluation/commons_portraits/README.md). The recorded FID was 194.9097 on C500 and 185.6498 on A100. The evaluation also reports KID as a secondary metric.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ncsnpp_ffhq_1024
```
