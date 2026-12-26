# Remade Fire on MetaX C500

Remade Fire is a Wan 2.1 text-to-video LoRA for fire effects. The workflow
uses the native BF16 Wan 2.1 14B weights and generates nine frames at
480 × 320 and 8 fps with 12 UniPC steps and guidance 6.

Run from the repository root with the shared C500 image. Set
`MUXI_RENDER_DEVICES` to two comma-separated render nodes in one MXLink
group.

```sh
tianyi/platforms/MUXI_C500/remade_fire/run.sh \
  --prompt 'A campfire flickers in a dark forest.' --seed 42 \
  --output /outputs/remade-fire.mp4
```

The launcher downloads the pinned weights on first use.
[Remade Fire](https://huggingface.co/Remade-AI/Fire/tree/f3a00d5ff02888ab7a7461066670ffdcba06ca8d) · [Wan 2.1 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_fire
```

The evaluator uses the 15 frozen VBench prompts and scores the recorded
16-dimension short-clip protocol on CPU.
[Evaluation](../../../../evaluation/vbench_t2v/README.md)
