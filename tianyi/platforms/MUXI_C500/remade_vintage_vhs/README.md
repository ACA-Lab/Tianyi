# Remade Vintage VHS on MetaX C500

Vintage VHS adds a VHS look to text-to-video generations from Wan 2.1
14B. The shared A100 runner applies the adapter to the BF16 model and
generates 29 frames at 480 × 320 and 16 fps. It uses 30 DPM++ steps,
guidance 6 and shift 5, with the denoiser sharded across two cards.

Run from the repository root with the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICES` to two comma-separated render nodes in one
MXLink group. The launcher downloads the pinned
[Vintage VHS adapter](https://huggingface.co/Remade-AI/Vintage-VHS/tree/e8cfc31642c91896f39efc242a5c2f5c54904a44)
and [Wan 2.1 base model](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4).

```sh
tianyi/platforms/MUXI_C500/remade_vintage_vhs/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 \
  --output /outputs/vintage-vhs.mp4
```

[VBench-T2V](../../../../evaluation/vbench_t2v/README.md) uses the frozen
15 prompts at seeds 42–56 and averages the 16 dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_vintage_vhs
```
