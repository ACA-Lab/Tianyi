# Remade Tsunami on MetaX C500

[Remade Tsunami](https://huggingface.co/Remade-AI/Tsunami) adds a large wave effect to text-generated video. The launcher downloads the adapter and [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B), merges the adapter on CPU and distributes the transformer across two cards.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICES` to two comma-separated render nodes in one MXLink group. The [A100 settings](../../../models/remade_tsunami/config.json) use 12 UniPC steps, guidance 6 and shift 5.

```sh
bash tianyi/platforms/MUXI_C500/remade_tsunami/run.sh \
  --prompt 'A huge wave sweeps over a coastal road' --seed 42 --output /outputs/wave.mp4
```

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) scores 15 short clips at 480 × 320. Each clip contains nine frames at 8 fps.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_tsunami
```
