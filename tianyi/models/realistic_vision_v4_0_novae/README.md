# Realistic Vision V4.0 noVAE

Generate a single image on an A100.

```sh
bash tianyi/models/realistic_vision_v4_0_novae/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v4_0_novae/bench.png
```

The run loaded the VAE included in the Diffusers snapshot. It generated 512 × 512 images in FP16 with 30 steps, guidance scale 5, EulerAncestralDiscreteScheduler and a CUDA random generator. The archived negative prompt is fixed in the configuration. [Published model](https://huggingface.co/SG161222/Realistic_Vision_V4.0_noVAE/tree/1685907c0283c7278ba26c5fe561506f564b48d3) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the text-to-image outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realistic_vision_v4_0_novae
```

The archived results give 79/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.74375**. [GenEval protocol](../../../evaluation/geneval/README.md)
