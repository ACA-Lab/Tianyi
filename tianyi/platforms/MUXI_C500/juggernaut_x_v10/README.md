# Juggernaut X v10 on MetaX C500

Juggernaut X v10 is an SDXL checkpoint for photorealistic text-to-image generation. The [Karras preset](config.json) generates 832 × 1216 images in 35 DPM++ 2M steps with guidance 5 and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the FP16 checkpoint and SDXL configuration from Hugging Face on first use. [C500 setup](../README.md#setup) · [Juggernaut X v10 weights](https://huggingface.co/RunDiffusion/Juggernaut-X-v10/tree/35e4f3ccbe745c3e1221715d04a452aaa1ee5761)

```sh
bash tianyi/platforms/MUXI_C500/juggernaut_x_v10/run.sh \
  --prompt 'a photograph of a cobblestone street after rain' --seed 42 --output /outputs/street.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_x_v10
```
