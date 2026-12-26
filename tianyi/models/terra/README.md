# Terra v2

Terra continues a short road clip using three initial frames and a trajectory command. The launcher uses one A100 and downloads the pinned world model and tokenizer from Hugging Face. The example writes seven 512 × 288 frames at 10 fps. [Model card and usage terms](https://huggingface.co/turing-motors/Terra)

Example inputs · [road-00.jpg](road-00.jpg) · [road-01.jpg](road-01.jpg) · [road-02.jpg](road-02.jpg)

```bash
GPU_ID=0 tianyi/models/terra/run.sh \
  --images /workspace/tianyi/models/terra/road-00.jpg \
           /workspace/tianyi/models/terra/road-01.jpg \
           /workspace/tianyi/models/terra/road-02.jpg \
  --command curving_to_left/curving_to_left_moderate --output /outputs/terra.mp4
```

Omit `--images` to use the author's three frames. The launcher downloads the trajectory template unless you supply a JSON file with `--trajectories`.
