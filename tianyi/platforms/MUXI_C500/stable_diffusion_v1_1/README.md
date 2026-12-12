# Stable Diffusion v1.1 on MetaX C500

[Stable Diffusion v1.1](https://huggingface.co/CompVis/stable-diffusion-v1-1/tree/574555a657f0c8d6e970a02c7e095e9d4220dcbf) generates 512 × 512 images from text. The C500 runner uses the [A100 settings](../../../models/stable_diffusion_v1_1/config.json) with the original VAE, FP16 weights, 25 PNDM steps and guidance 7.5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/stable_diffusion_v1_1/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/sd11.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts with seeds 42–141. Both platforms matched 78 of 80 single-object prompts and 6 of 20 two-object prompts, giving a mean score of **0.6375**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_v1_1
```
