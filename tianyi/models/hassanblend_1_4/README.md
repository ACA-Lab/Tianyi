# HassanBlend 1.4

Generate a single image on an A100.

```sh
bash tianyi/models/hassanblend_1_4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hassanblend_1_4/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 20 steps, guidance scale 7.5, PNDMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/hassanblend/hassanblend1.4/tree/b486f1b5c624e7647a94eb8298943aa528aa6641) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model hassanblend_1_4
```

The archived results give 77/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.68125**. [GenEval protocol](../../../evaluation/geneval/README.md)
