# Ghibli Diffusion on MetaX C500

Ghibli Diffusion is a Stable Diffusion checkpoint for hand-painted animation-style images. C500 and A100 use the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/nitrosocke/Ghibli-Diffusion/tree/7600fd7538c9030fb60fa7bca17bf048c86466b3)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/ghibli_diffusion/run.sh \
  --prompt 'ghibli style, a hillside village in sunlight' --seed 42 \
  --output /outputs/ghibli_diffusion/village.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.6125** and A100 scored **0.6375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ghibli_diffusion
```
