# Baka Diffusion on MetaX C500

[Baka Diffusion](https://huggingface.co/Hosioka/Baka-Diffusion/tree/9fa76a562407d69b833795ae55c53feb940eb2ff)
is a Stable Diffusion 1.x model for generating illustrations from text.
The C500 launcher uses the [A100 pipeline](../../../models/baka_diffusion/infer.py)
with the same FP16 weights, 25 DDIM steps and guidance scale 7.5.

## Inference

[Build the shared image and select a card](../README.md#setup). The first
run downloads the checkpoint from Hugging Face. The command below writes
a 512 × 512 image to `outputs/baka_diffusion/bench.png`.

```sh
bash tianyi/platforms/MUXI_C500/baka_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/baka_diffusion/bench.png
```

## Evaluation

Run [GenEval](../../../../evaluation/geneval/MUXI_C500.md#baka-diffusion-on-metax-c500)
on the first 100 prompts with seeds 42–141. Each prompt produces one image.
C500 scored 0.72500 and A100 scored 0.70625.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model baka_diffusion
```
