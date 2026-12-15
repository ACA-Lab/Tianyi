# OpenDalle v1.1 on MetaX C500

[OpenDalle v1.1](https://huggingface.co/dataautogpt3/OpenDalleV1.1) is an SDXL text-to-image model. Both platforms load the FP16 Diffusers components and use the [same settings](../../../models/open_dalle_v1_1/config.json) for 768 × 768 images, 20 Euler ancestral steps and guidance 7.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the model from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/open_dalle_v1_1/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/open_dalle_v1_1.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. The CPU scorer averages the single-object and two-object success rates.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model open_dalle_v1_1
```
