# Elden Ring Diffusion on MetaX C500

Elden Ring Diffusion is a Stable Diffusion checkpoint for fantasy illustrations. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/nitrosocke/elden-ring-diffusion/tree/9a62d6f236829197d4aa9f314c7e488cbe3531d1)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/elden_ring_diffusion/run.sh \
  --prompt 'a ruined castle on a mountain' --seed 42 \
  --output /outputs/elden_ring_diffusion/castle.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.7** and A100 scored **0.68125**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model elden_ring_diffusion
```
