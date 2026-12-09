# CloneDiffusion on MetaX C500

CloneDiffusion is a Stable Diffusion model that generates images from
text. The C500 launcher uses the same Diffusers components and inference
code as A100. Both use FP16, 512 × 512 output, 50 PNDM steps, guidance
7.5 and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/TryStar/CloneDiffusion/tree/56a2078d66e5e0748769989e0ba0796b93cc87c7)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/clone_diffusion/run.sh \
  --prompt 'an illustration of a metal helmet on a workbench' --seed 42 \
  --output /outputs/clone_diffusion/helmet.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model clone_diffusion
```
