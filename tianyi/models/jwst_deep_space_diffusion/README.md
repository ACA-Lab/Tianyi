# JWST Deep Space Diffusion

Generate an image on one A100.

```sh
bash tianyi/models/jwst_deep_space_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/jwst_deep_space_diffusion/bench.png
```

The archived loader used the FP16 Diffusers pipeline with the checkpoint's PNDMScheduler. Its sampling configuration specifies 512 × 512 images, 50 steps, guidance 7.5 and a CPU random generator. [Published model](https://huggingface.co/dallinmackay/JWST-Deep-Space-diffusion/tree/774475adc0d65536f83d3e268371f02e2880c431) · [Sampling parameters](config.json)

Run the full 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model jwst_deep_space_diffusion
```

The archived detector scored 79/80 for single objects and 8/20 for two objects. The mean category accuracy is **0.69375**. [GenEval protocol](../../../evaluation/geneval/README.md)
