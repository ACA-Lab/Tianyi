# NoobAI XL 1.1 on MetaX C500

[NoobAI XL 1.1](https://huggingface.co/Laxhar/noobai-XL-1.1) is an SDXL
text-to-image model trained on tagged illustrations. The runner downloads
the Diffusers components from Hugging Face and uses the author's Euler a
sampler with 30 steps, guidance 6 and an 832 × 1216 canvas.

## Generate an image

[Build the C500 image](../README.md#setup) and
select one card. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/noobai_xl_1_1/run.sh \
  --prompt 'a stone bridge over a forest stream' --seed 42 \
  --output /outputs/noobai_xl_1_1/bridge.png
```

## Evaluate on GenEval

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model noobai_xl_1_1
```

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with CPU seeds 42–141. On C500, the model
matched 72 of 80 single-object prompts and 9 of 20 two-object prompts.
The mean of the two accuracies was **0.675**.
