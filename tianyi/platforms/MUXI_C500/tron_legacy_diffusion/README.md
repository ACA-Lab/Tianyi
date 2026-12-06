# Tron Legacy Diffusion on MetaX C500

Tron Legacy Diffusion is a Stable Diffusion checkpoint for generating images in the visual style of *Tron: Legacy*. C500 uses the A100 inference entry point with the same FP16 weights, 512 × 512 output, 50 PNDM steps, guidance 7.5, an empty negative prompt, and CPU-seeded noise. [Published checkpoint](https://huggingface.co/dallinmackay/Tron-Legacy-diffusion/tree/bd23ff9056fdda0615ed8346632353a2b0282699)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/tron_legacy_diffusion/run.sh \
  --prompt 'trnlgcy, a motorcycle on a dark street lined with blue lights' \
  --seed 42 --output /outputs/light-cycle.png
```

## Evaluation

Both platforms scored **0.6000** mean category accuracy on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tron_legacy_diffusion
```
