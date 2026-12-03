# LibreFLUX

The launcher downloads the pinned [LibreFLUX release](https://huggingface.co/jimmycarter/LibreFLUX) and runs its custom Diffusers pipeline on one A100 with model CPU offload.

```bash
bash tianyi/models/libreflux/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model libreflux
```

The archived [GenEval100](../../../evaluation/geneval/) run used the pipeline's default 1024×1024 size, 28 steps, guidance 3.5, and the negative prompt `blurry`. The detector marked 76/80 single-object images and 12/20 two-object images correct. Mean category accuracy was **0.775**.
