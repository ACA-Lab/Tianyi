# HunyuanVideo T2V Q4_K_M on MetaX C500

HunyuanVideo generates a 49-frame video from a text prompt at 1280 × 720
and 16 fps. It uses the [A100 workflow](../../../models/hunyuan_video_t2v_q4_k_m/workflow.json)
with 50 Euler steps, the simple schedule, shift 7 and guidance 6.
The C500 implementation runs the BF16 patch projection on a host CPU
with AVX-512F and AVX-512DQ.

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. The launcher downloads the [GGUF checkpoint](https://huggingface.co/city96/HunyuanVideo-gguf),
[text encoders](https://huggingface.co/calcuis/hunyuan-gguf) and
[VAE](https://huggingface.co/Kijai/HunyuanVideo_comfy) on first use.

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_video_t2v_q4_k_m/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the same 15
prompts and CPU seeds 42–56 as A100. It scores the H.264 videos on CPU
and reports the mean across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_video_t2v_q4_k_m
```
