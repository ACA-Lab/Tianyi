# Neta Lumina v1.0 on MetaX C500

[Neta Lumina](https://huggingface.co/neta-art/Neta-Lumina/tree/65c078e75781946e9f3423fe41457adae3eba3cd)
generates anime images from text. The [A100 workflow](../../../models/neta_lumina_v1/workflow.json)
loads the all-in-one BF16 checkpoint and adds the instruction prefix to
each prompt. Both platforms use 30 `res_multistep` steps at 1024 × 1024
with the `linear_quadratic` schedule, CFG 5 and shift 6.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The runner
uses ComfyUI 0.9.0 and downloads the checkpoint on first use.

```sh
bash tianyi/platforms/MUXI_C500/neta_lumina_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and seeds 42–141. The CPU evaluator accepted 70 of 80 single-object
images and 12 of 20 two-object images on C500. Mean category accuracy
was 0.7375 on C500 and 0.70625 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model neta_lumina_v1
```
