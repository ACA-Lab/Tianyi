# Proteus v0.1 on MetaX C500

[Proteus v0.1](https://huggingface.co/dataautogpt3/ProteusV0.1)
is an SDXL text-to-image model. The shared loader downloads the Diffusers
components, including the bundled VAE used for both benchmark runs.
The publisher's example loads [a different VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix).

## Inference

[Build the shared C500 image and select a card](../README.md#setup).
For KDPM2 Ancestral sampling, place the [A100 noise table](../pyramid_flow_sd3/README.md#inference)
`a100-trig.npz` in `outputs/` on the C500 host.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/proteus_v0_1/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The [GenEval settings](config.json) use FP16, 1024 × 1024 images,
20 KDPM2 Ancestral steps, guidance 7 and the publisher's negative prompt.
The UNet attention output projections accumulate in FP32 and return FP16.

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#proteus-v01-on-c500)
scores the first 100 prompts with seeds 42–141. Use the paired A100 command
in the evaluation guide to match the C500 settings. Mean category accuracy
was **0.86875** on C500 and **0.90000** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_1
```
