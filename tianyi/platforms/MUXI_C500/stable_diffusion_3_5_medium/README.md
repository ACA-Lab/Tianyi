# Stable Diffusion 3.5 Medium on MetaX C500

Stable Diffusion 3.5 Medium is a text-to-image transformer. The C500
runner uses the [A100 loader](../../../models/stable_diffusion_3_5_medium/infer.py)
and [generation settings](../../../models/stable_diffusion_3_5_medium/config.json).
Both CLIP encoders, T5, the transformer and the VAE run in BF16. The model
generates 1024 × 1024 images in 40 FlowMatch Euler steps with guidance 4.5
and a T5 sequence length of 512.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and accept
the license for [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/tree/b940f670f0eda2d07fbb75229e779da1ad11eb80).
Set `HF_TOKEN` for the first download and run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/stable_diffusion_3_5_medium/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_diffusion_3_5_medium/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with device seeds 42–141. Mask2Former scores the generated images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_3_5_medium
```
