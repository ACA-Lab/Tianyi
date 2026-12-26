# Terra v2 on MetaX C500

Terra continues a road clip from three initial frames and a trajectory.
The launcher downloads the same [world model and tokenizer](https://huggingface.co/turing-motors/Terra/tree/c6cbb419fd2b1b49b4b3fca8373207b33a4f7374)
as A100 and writes seven 512 × 288 frames at 10 fps.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

```sh
tianyi/platforms/MUXI_C500/terra/run.sh \
  --command curving_to_left/curving_to_left_moderate --output /outputs/terra.mp4
```

Use `--images` and `--trajectories` to supply your own input. The
[continuation evaluation](../../../../evaluation/terra_continuation/README.md)
scores adjacent generated-frame similarity over the same 15 author trajectories.

```sh
python3 -m evaluation.terra_continuation.evaluate_MUXIC500
```
