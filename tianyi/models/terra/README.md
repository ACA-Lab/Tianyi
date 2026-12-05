# Terra v2

Terra continues a short road clip using three initial frames and a trajectory command. The launcher uses one A100 and downloads the pinned world model and tokenizer from Hugging Face. The default example writes seven 512 × 288 frames at 10 fps. [Model card and usage terms](https://huggingface.co/turing-motors/Terra)

```bash
GPU_ID=0 tianyi/models/terra/run.sh \
  --command curving_to_left/curving_to_left_moderate --output /outputs/terra.mp4
```

Use `--images` and `--trajectories` to supply three frames and a trajectory JSON. See the model repository for the input layout.
