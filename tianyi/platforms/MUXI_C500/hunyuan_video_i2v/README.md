# HunyuanVideo-I2V on MetaX C500

HunyuanVideo-I2V animates a still image from a text prompt. The [A100 configuration](../../../models/hunyuan_video_i2v/config.json) uses the 720p stability preset, CPU offload and 50 reverse-flow steps with shift 7, guidance 1 and embedded guidance 6. The transformer runs in BF16 and the VAE and text encoders use FP16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node and place an image at `outputs/input.jpg`. The first run downloads [HunyuanVideo-I2V](https://huggingface.co/tencent/HunyuanVideo-I2V), [LLaVA](https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-transformers) and [CLIP](https://huggingface.co/openai/clip-vit-large-patch14) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_video_i2v/run.sh \
  --image /outputs/input.jpg --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 square inputs and seeds 42 through 56. The sampler preserves the square aspect ratio and produces 33 frames at 960 × 960 and 24 fps. The CPU scorer evaluates all ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model hunyuan_video_i2v
```
