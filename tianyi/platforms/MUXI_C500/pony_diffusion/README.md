# Pony Diffusion on MetaX C500

Pony Diffusion generates images of ponies and other subjects from text. C500 uses the same FP16 Diffusers checkpoint and inference settings as A100, with 512 × 512 output, 50 PNDM steps, guidance 7.5, and a CPU generator. [Pony Diffusion weights](https://huggingface.co/AstraliteHeart/pony-diffusion/tree/7e5678cde31921f43252c69eaf461c1ae9d674ca)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the pinned checkpoint from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/pony_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval scored the same 100 prompts on both platforms. The mean category accuracy was **0.6125** on C500 and **0.5875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_diffusion
```
