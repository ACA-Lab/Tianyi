# AbyssOrangeMix2 on MetaX C500

AbyssOrangeMix2 is a Stable Diffusion checkpoint for anime-style images.
C500 uses the A100 loader with the same FP16 weights and PNDM scheduler.
Evaluation uses 512 × 512 output, 50 steps, and guidance 7.5.
[Published checkpoint](https://huggingface.co/WarriorMama777/AbyssOrangeMix2/tree/a2427a3bfcf8b3a9e47e4eb67ddb307040f01d83)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/abyss_orange_mix_2/run.sh \
  --prompt 'an anime illustration of a sunlit greenhouse' --seed 42 \
  --output /outputs/abyss_orange_mix_2/greenhouse.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.68750**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model abyss_orange_mix_2
```
