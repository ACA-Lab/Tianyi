# HunyuanVideo-I2V on MLU590

Tencent's image-to-video sampler animates a reference image using LLaVA-Llama-3 8B and CLIP ViT-L/14. The shared image downloads the published checkpoint and encoders from Hugging Face. The workflow uses 50 reverse Euler steps, flow shift 7, embedded guidance 6 and stability mode. [Tencent weights](https://huggingface.co/tencent/HunyuanVideo-I2V/tree/3914f209367854b5e470f062c33159d5ab139e1e) · [Author sampler](https://github.com/Tencent-Hunyuan/HunyuanVideo-I2V/tree/c8bba70b9517f08d770a9a2a3d1e93cc6d5b7949)

## Inference

The sampler uses BF16 denoising with native MLU FlashAttention and an FP16 VAE. Sequential CPU offload moves model weights to the MLU for each forward pass. With a square reference, the 720p stability workflow generates 960 × 960 video.

Example input · [bear.jpg](../../../models/hunyuan_video_i2v/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/hunyuan_video_i2v/run.sh \
  --image /workspace/tianyi/models/hunyuan_video_i2v/bear.jpg \
  --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/hunyuan_video_i2v/sample.mp4
```

## Evaluation

VBench-I2V uses the 15 official condition images and checks that each output contains 33 frames. It scores all ten dimensions on MLU590. The archived mean was **0.737466**. [VBench-I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model hunyuan_video_i2v
```
