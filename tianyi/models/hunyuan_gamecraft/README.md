# Hunyuan-GameCraft

Generate a video from an image, a scene prompt and a navigation action. The
A100 preset produces 33 frames at 1216 × 704 and 24 fps, with six denoising steps
and CPU offloading. The launcher downloads the
[GameCraft checkpoint](https://huggingface.co/tencent/Hunyuan-GameCraft-1.0)
from Hugging Face on first use.

Example input · [start.jpg](start.jpg)

```bash
tianyi/models/hunyuan_gamecraft/run.sh \
    --image /workspace/tianyi/models/hunyuan_gamecraft/start.jpg --prompt "A kitchen interior" \
    --action left --seed 42 --output outputs/gamecraft.mp4
```

Use `W`, `S`, `A`, `D` to translate or `left`, `right`, `up`, `down` to
rotate. See [WBench evaluation](../../../evaluation/wbench_navigation/) for
the 15-case benchmark.
