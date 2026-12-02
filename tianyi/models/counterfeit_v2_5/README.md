# Counterfeit v2.5

Generate a single image on an A100.

```sh
bash tianyi/models/counterfeit_v2_5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/counterfeit_v2_5/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 20 steps, guidance scale 7.5, DDIMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/gsdf/Counterfeit-V2.5/tree/93c5412baf37cbfa23a3278f7b33b0328db581fb) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model counterfeit_v2_5
```

The archived results give 70/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.6125**. [GenEval protocol](../../../evaluation/geneval/README.md)
