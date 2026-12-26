# Wan2.2 I2V Arcshot LoRA on MetaX C500

Arcshot moves the camera around the subject in a reference image. The
shared runner applies the rank-16 LoRA to Wan2.2's high-noise expert at
strength 0.8. Both platforms use the BF16 experts and FP16 UMT5, with
40 Euler steps split at 20, CFG 3.5 and shift 8. Generated clips have
33 frames at 480 × 480 and 16 fps.
[Arcshot adapter](https://huggingface.co/wangkanai/wan22-fp16-i2v-loras/blob/1dba40bd61be9efac20cafa5b32e9f232bc32eef/loras/wan/wan22-camera-arcshot-rank16-v2-high.safetensors) · [Wan2.2 weights](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3)

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.
The launcher downloads the pinned weights from Hugging Face.

Example input · [bear.jpg](../../../models/wan22_i2v_arcshot/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/wan22_i2v_arcshot/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_arcshot/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/arcshot.mp4
```

## Evaluation

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/) uses the
frozen 15 image and prompt pairs and scores one clip per prompt.

The evaluator encodes each clip with x264 at CRF 18 before CPU scoring.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_arcshot
```
