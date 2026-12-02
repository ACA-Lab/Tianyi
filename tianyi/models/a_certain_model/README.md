# A Certain Model

Generate a single image on an A100.

```sh
bash tianyi/models/a_certain_model/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/a_certain_model/bench.png
```

The archived run loaded the Diffusers components in FP16, then used its bundled VAE in FP32 for decoding. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/JosephusCheung/ACertainModel/tree/02fc9a2dccf7ebce834fb17f53a304dc77d679ba) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model a_certain_model
```

The archived results give 77/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.73125**. [GenEval protocol](../../../evaluation/geneval/README.md)
