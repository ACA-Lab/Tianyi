# FLUX.1 Schnell–Dev merged FP8 on MetaX C500

This [single checkpoint](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged-fp8-4step)
combines the diffusion model, text encoders and VAE. The C500 runner loads
the [A100 workflow](../../../models/flux_schnell_dev_merged_fp8/workflow.json)
and changes the sampler from 28 steps to the author's four-step setting.
Both runs use BF16 for sampling and VAE decoding, four Euler steps,
the simple schedule, CFG 1 and an empty negative prompt at 1024 × 1024.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the FP8 checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_schnell_dev_merged_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt with seeds 42–141 and scores the 100 images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_schnell_dev_merged_fp8
```
