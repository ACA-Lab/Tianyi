# Proteus v0.3 on MetaX C500

[Proteus v0.3](https://huggingface.co/dataautogpt3/ProteusV0.3/tree/915e423763ae349867d2f5b74a0ee750535e3fd2) is an SDXL model that generates images from text.
The author's Diffusers example pairs the checkpoint with the
[FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd)
and uses 20 KDPM2 ancestral steps at 1024 × 1024 with guidance 7.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The shared C500
image downloads the model and VAE on first use.

```sh
bash tianyi/platforms/MUXI_C500/proteus_v0_3/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/proteus_v0_3/bench.png
```

## Evaluation

Run the first 100 GenEval prompts with CPU seeds 42–141. The
[GenEval guide](../../../../evaluation/geneval/MUXI_C500.md#proteus-v03-on-c500)
includes the matching A100 command and scoring instructions.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model proteus_v0_3
```
