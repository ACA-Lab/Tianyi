# LibreFLUX on MetaX C500

[LibreFLUX](https://huggingface.co/jimmycarter/LibreFLUX) is a text-to-image model with a custom Diffusers pipeline. The [A100 implementation](../../../models/libreflux/infer.py) loads the published BF16 weights and offloads inactive components to the CPU.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the pinned weights and pipeline from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/libreflux/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The pipeline generates a 1024 × 1024 image in 28 steps with guidance 3.5 and the negative prompt `blurry`. It draws the initial noise from a seeded CPU generator.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. The CPU detector scores one image per prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model libreflux
```
