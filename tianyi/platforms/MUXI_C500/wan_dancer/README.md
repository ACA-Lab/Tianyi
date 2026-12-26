# Wan-Dancer 14B on MetaX C500

Wan-Dancer turns a reference image and a text prompt into a dance video.
The global stage plans the motion in 48 steps. The local stage refines it
in 24 steps. Both use BF16, guidance 5 and shift 5, sharing the sequence
across two cards.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICES` to two comma-separated render nodes on the same host.
The launcher downloads the
[weights](https://huggingface.co/Wan-AI/Wan-Dancer-14B/tree/85ce88dd8d025459dcf0fe93982d6da8b9002957)
and uses the first five seconds of the author's
[K-pop track](https://github.com/Wan-Video/Wan-Dancer/blob/e6c87a94ec733230dac15b924c015f6e6501e618/gen_video/music/KPopDance.WAV).

Example input · [full-person.jpg](../../../models/wan_dancer/full-person.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan_dancer/run.sh \
  --image /workspace/tianyi/models/wan_dancer/full-person.jpg \
  --prompt 'A person turns and raises both arms' \
  --seed 42 --output /outputs/dance.mp4
```

## Evaluation

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) uses the same 15
images, prompts and seeds as A100. The model generates 149 frames per
request. Trimming the soundtrack to 4.8 seconds leaves 144 frames at
720 × 1280 and 30 fps.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan_dancer
```
