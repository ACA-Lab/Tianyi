# Wan2.1 I2V 14B with LightX2V on MetaX C500

Wan2.1 animates an input image from a text prompt. LightX2V uses the same BF16 weights, 50 denoising steps, guidance 5 and shift 5 as A100. It preserves the input aspect ratio within the 480p pixel budget and writes 81 frames at 16 fps. On C500, long unmasked attention calls use MetaX FlashAttention. The first run downloads the [author's checkpoint](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node and place an input image at `outputs/input.jpg`. From the repository root, run:

```sh
bash tianyi/platforms/MUXI_C500/wan21_lightx2v_i2v_14b/run.sh \
  --image /outputs/input.jpg --prompt 'Waves roll gently toward the shore' \
  --seed 42 --output /outputs/wan21_lightx2v_i2v_14b/sample.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) downloads the 15 official input images, generates the corresponding videos and scores ten dimensions on CPU. The archived C500 score was 0.788942, compared with 0.802766 when the same CPU scorer evaluated the A100 videos.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_lightx2v_i2v_14b
```
