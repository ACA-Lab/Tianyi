# Disco Diffusion Style on MetaX C500

Disco Diffusion Style is a Stable Diffusion checkpoint fine-tuned for the
Disco Diffusion look. C500 and A100 use FP16, 512 × 512 output, 50 PNDM
steps, guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/sd-dreambooth-library/disco-diffusion-style/tree/c1bbf9c8e7f66099e8bb402ece196a36651aa640)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/disco_diffusion_style/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/disco_diffusion_style/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.66875** and A100 scored **0.64375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model disco_diffusion_style
```
