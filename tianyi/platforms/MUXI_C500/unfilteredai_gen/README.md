# UnfilteredAI NSFW-gen on MetaX C500

NSFW-gen is an SDXL text-to-image model. The [A100 loader](../../../models/unfilteredai_gen/infer.py)
downloads the [published components](https://huggingface.co/UnfilteredAI/NSFW-gen/tree/0fa8176a9e6a313a17c7f76ebf6a41b85a95fd55)
individually. It selects the FP16 U-Net and VAE files, runs both text encoders
and the U-Net in FP16, and decodes the image in FP32.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card. The runner uses 50 Euler
ancestral steps at 512 × 512 with guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/unfilteredai_gen/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) uses the
first 100 prompts with CPU seeds 42–141 and an empty negative prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unfilteredai_gen
```
