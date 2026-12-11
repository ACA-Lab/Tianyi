# StoryMem on MetaX C500

StoryMem generates a video from a prompt and an image used as visual memory.
The single-shot workflow uses both rank-128 adapters on Wan2.2 I2V A14B,
with BF16 FSDP across three C500 cards. It takes eight UniPC steps at CFG 3.5
and generates 17 frames at 16 fps.

Build the shared C500 image and set `MUXI_RENDER_DEVICES` to three allocated
render nodes in one MXLink group, separated by commas. Put the reference
image in `outputs/` and run from the repository root.

```sh
tianyi/platforms/MUXI_C500/storymem/run.sh --image /outputs/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/storymem/sample.mp4
```

The launcher downloads the public weights on first use.
[StoryMem adapters](https://huggingface.co/Kevin-thu/StoryMem/tree/6dc32f376da3a4552b871ae85b03221ba50dd1f6) · [Wan2.2 I2V A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model storymem
```

The evaluator uses 15 official VBench I2V images as independent memory
references and averages the ten single-shot video scores on CPU.
[Evaluation setup](../../../../evaluation/vbench_i2v/README.md)
