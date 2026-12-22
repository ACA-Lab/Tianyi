# Wan2.2 Fun A14B Control Q6_K on MetaX C500

This video model takes a driving clip, a reference image and a caption. The
shared ComfyUI workflow uses the same
[high- and low-noise Q6_K experts](https://huggingface.co/QuantStack/Wan2.2-Fun-A14B-Control-GGUF/tree/26d412a4bec09e1324fc80654dcee0d58218db52),
FP16 UMT5 encoder and Wan2.1 VAE on C500 and A100.

Set `MUXI_RENDER_DEVICE` to the allocated card and use the
[shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).
Place the reference image and driving clip in `outputs/`. The launcher
downloads the pinned weights from Hugging Face.

```bash
tianyi/platforms/MUXI_C500/wan22_fun_a14b_control_q6_k/run.sh \
  --image /outputs/reference.png --control /outputs/driving.mp4 \
  --prompt 'A dancer raises both arms' --seed 42 --output /outputs/dancer.mp4
```

## Evaluation

The [X-Dance evaluation](../../../../evaluation/xdance_video_control/)
generates 33 frames at 480 × 832 and 16 fps, using 12 UniPC steps split
evenly between the two experts, CFG 3.5 and shift 3.

```sh
python3 -m evaluation.xdance_video_control.evaluate_MUXIC500 --model wan22_fun_a14b_control_q6_k
```
