# mo-di-diffusion on MetaX C500

mo-di-diffusion is a Stable Diffusion checkpoint for animated character illustrations. C500 and A100 use the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/nitrosocke/mo-di-diffusion/tree/e3106d24aa8c37bf856257daea2ae789eabc4d70)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/mo_di_diffusion/run.sh \
  --prompt 'modern disney style, a fox with a red scarf' --seed 42 \
  --output /outputs/mo_di_diffusion/fox.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.525** and A100 scored **0.55**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mo_di_diffusion
```
