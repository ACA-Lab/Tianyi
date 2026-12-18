# UnfilteredAI NSFW-gen v2 on MetaX C500

[UnfilteredAI NSFW-gen v2](https://huggingface.co/UnfilteredAI/NSFW-gen-v2) is a text-to-image model based on SDXL. It uses the UNet and Euler ancestral scheduler from the same Hugging Face revision.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card. The runner reads the
[A100 configuration](../../../models/unfilteredai_gen_v2/config.json) for
512 × 512 images, 50 Euler ancestral steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/unfilteredai_gen_v2/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts. Both platforms use a CPU generator with
seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model unfilteredai_gen_v2
```
