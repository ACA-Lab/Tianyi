# HY-OmniWeaving

The author's single-GPU image-to-video pipeline uses BF16, FlashAttention 2,
50 denoising steps, and 81 frames at 16 fps. The launcher retrieves the original
checkpoint and its auxiliary encoders from Hugging Face and ModelScope.

Example input · [bench.jpg](bench.jpg)

```bash
bash tianyi/models/hy_omniweaving/run.sh --image /workspace/tianyi/models/hy_omniweaving/bench.jpg \
    --prompt "The camera slowly moves toward the subject." \
    --seed 42 --output outputs/video.mp4
python3 -m evaluation.vbench_i2v.evaluate --model hy_omniweaving
```

The archived 15-video run `M002029-i2v-04` scored **0.8091686218908756**
on the ten-dimension [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md).

[Author code](https://github.com/Tencent-Hunyuan/OmniWeaving/tree/8a741ab251939eff1f0ee25f3de59fbf7b8ac3fe) · [Weights](https://huggingface.co/tencent/HY-OmniWeaving/tree/ddb4e6debe169398701dcc39b175f6a3c1a7538e)
