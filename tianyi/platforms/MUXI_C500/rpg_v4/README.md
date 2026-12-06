# RPG v4 on MetaX C500

RPG v4 is a Stable Diffusion 1.5 checkpoint designed for fantasy characters and scenes. C500 uses the same FP16 checkpoint and CLIP encoder as A100, with 512 × 512 output, 20 DDIM steps, guidance 7.5, and a seeded CUDA generator. [Published checkpoint](https://huggingface.co/Anashel/rpg/tree/e3674bda6439556247b07e088010ab8f609e7d6b)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned checkpoint, text encoder, and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/rpg_v4/run.sh \
  --prompt 'a traveler in a lantern-lit medieval city' --seed 42 \
  --output /outputs/traveler.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.69375** on C500 and **0.71875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rpg_v4
```
