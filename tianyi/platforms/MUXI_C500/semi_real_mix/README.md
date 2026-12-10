# SemiRealMix on MetaX C500

SemiRealMix is a Stable Diffusion checkpoint for generating text-guided
images with a semi-realistic style. C500 uses the A100 loader and pinned
FP16 weights at 512 × 512 with 50 PNDM steps and guidance 7.5.
[Published checkpoint](https://huggingface.co/robotjung/SemiRealMix/tree/d968b1ded834616c12db0b857a4c359e72d7a9fe)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/semi_real_mix/run.sh \
  --prompt 'a portrait of a hiker by a mountain stream' --seed 42 \
  --output /outputs/semi_real_mix/hiker.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.74375** and A100 scored **0.71250**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model semi_real_mix
```
