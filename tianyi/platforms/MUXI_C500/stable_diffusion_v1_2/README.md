# Stable Diffusion v1.2 on MetaX C500

[Stable Diffusion v1.2](https://huggingface.co/CompVis/stable-diffusion-v1-2/tree/f519eebf1372598b85ab317ec273a63ebeddd5eb) generates 512 × 512 images from text. The C500 runner uses the [A100 settings](../../../models/stable_diffusion_v1_2/config.json) with the original VAE, FP16 weights, 25 PNDM steps and guidance 7.5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/stable_diffusion_v1_2/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/sd12.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts with seeds 42–141. Both platforms scored **0.6125** across the 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_v1_2
```
