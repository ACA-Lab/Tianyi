# Future Diffusion on MetaX C500

Future Diffusion is a Stable Diffusion checkpoint for science-fiction illustrations. Both platforms use the same FP16 components, 512 × 512 output, 50 DDIM steps, guidance 7.5, and a seeded CPU generator. C500 runs CLIP on two identical rows for each single prompt and uses the first output. [Published model](https://huggingface.co/nitrosocke/Future-Diffusion/tree/dd9e03cd81a14d8b23db10ecd66ac22c4e5bd064)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/future_diffusion/run.sh \
  --prompt 'a science-fiction illustration of a lunar research station' --seed 42 --output /outputs/station.png
```

## Evaluation

With the shared GenEval scorer, the archived 100-prompt outputs scored **0.68125** on C500 and **0.71250** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model future_diffusion
```
