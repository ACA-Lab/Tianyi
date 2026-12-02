# 7th Test

Generate a single image on an A100.

```sh
bash tianyi/models/seventh_test/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/seventh_test/bench.png
```

The archived run loaded the Diffusers components in FP16, then used its bundled VAE in FP32 for decoding. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/syaimu/7th_test/tree/8ad38905b6e2a7b9aea080ff04548ab96dd859dd) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model seventh_test
```

The archived results give 79/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.71875**. [GenEval protocol](../../../evaluation/geneval/README.md)
