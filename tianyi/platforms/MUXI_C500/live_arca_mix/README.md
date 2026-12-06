# LiveArcaMix on MetaX C500

LiveArcaMix is a Stable Diffusion 1.5 checkpoint for anime-style images. Both platforms load the FP16 checkpoint with its embedded text encoder. The runner downloads the checkpoint and tokenizer configuration on first use and generates 512 × 512 images with 50 DDIM steps, guidance 7.5, and a CPU random generator. [LiveArcaMix weights](https://huggingface.co/0RisingStar0/LiveArcaMix/tree/4be4e53b8f43b35864f1f3665f50261f9788629f)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/live_arca_mix/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/livearca.png
```

## Evaluation

The C500 inference command scored **0.6125** on the 100-prompt GenEval subset. The aligned archive runner scored **0.5875** on C500, and the A100 reference scored **0.600** with the same scorer. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model live_arca_mix
```
