# Archer Diffusion on MetaX C500

Archer Diffusion is a Stable Diffusion checkpoint for cel-shaded illustrations. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/nitrosocke/archer-diffusion/tree/e8c782c846f95297d8dc73f08d3a38f3bdd11caf)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/archer_diffusion/run.sh \
  --prompt 'a detective in a city at night' --seed 42 \
  --output /outputs/archer_diffusion/detective.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.7125**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model archer_diffusion
```
