# Explicit Freedom WAI on MetaX C500

[Explicit Freedom WAI](https://huggingface.co/stablediffusionapi/explicit-freedom-nsfw-wai) is an SDXL text-to-image checkpoint. The runner downloads the Diffusers components from Hugging Face and uses both CLIP text encoders.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card. The runner reads the
[A100 configuration](../../../models/explicit_freedom_wai/config.json) for
512 × 512 images, 50 Euler steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/explicit_freedom_wai/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts. Both platforms use a CPU generator with
seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model explicit_freedom_wai
```
