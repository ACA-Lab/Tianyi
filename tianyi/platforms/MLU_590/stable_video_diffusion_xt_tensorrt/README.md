# Stable Video Diffusion XT 1.1 on MLU590

SVD-XT animates a still image into 25 frames at 640 × 384. The A100 demo builds a TensorRT engine from the [optimized UNet graph](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1-tensorrt). The MLU590 adapter executes the same graph with PyTorch operators. It computes spatial attention in chunks of five frames to limit memory use.

## Inference

The launcher downloads the graph from Hugging Face and the [encoder, VAE and scheduler](https://modelscope.cn/models/stabilityai/stable-video-diffusion-img2vid-xt-1-1) from ModelScope. For a new shared `HF_HOME`, run `python3 -m scripts.build_mlu590_sincos` once on an A100 to prepare the noise tables.

Example input · [bench.jpg](../../../models/stable_video_diffusion_xt_tensorrt/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/stable_video_diffusion_xt_tensorrt/run.sh \
  --image /workspace/tianyi/models/stable_video_diffusion_xt_tensorrt/bench.jpg \
  --seed 42 --output /outputs/svd.mp4
```

Euler sampling takes 25 steps. Guidance increases from 1 to 3 across the frames. The model uses 7 fps for conditioning and saves the MP4 at 10 fps.

## VBench I2V

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model stable_video_diffusion_xt_tensorrt
```

The evaluator downloads the 15 reference images, generates one clip per image with seeds 42–56 and reports the mean of ten VBench I2V scores.
