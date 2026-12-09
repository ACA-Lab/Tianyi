# Lowpoly World on MetaX C500

Lowpoly World is a Stable Diffusion checkpoint for low-poly images. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/MirageML/lowpoly-world/tree/23274b1345db057c77752f50700d132282491591)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/lowpoly_world/run.sh \
  --prompt 'a low-poly tree on a small island' --seed 42 \
  --output /outputs/lowpoly_world/island.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.60625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lowpoly_world
```
