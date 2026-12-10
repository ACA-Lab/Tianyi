# BracingEvoMix v1 on MetaX C500

BracingEvoMix v1 is a Stable Diffusion checkpoint for text-to-image
generation. C500 uses the A100 loader with FP16 text encoding and denoising
and FP32 VAE decoding. Both use 512 × 512 output, 50 DDIM steps, and guidance 7.5.
[Published checkpoint](https://huggingface.co/sazyou-roukaku/BracingEvoMix/tree/fc6b0c84c209824bcf961185ec3f4b9c1c591699) · [SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/bracing_evo_mix_v1/run.sh \
  --prompt 'an illustration of a tram crossing a stone bridge' --seed 42 \
  --output /outputs/bracing_evo_mix_v1/tram.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.81875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bracing_evo_mix_v1
```
