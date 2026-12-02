# Realistic Vision V5.1 noVAE

Generate a single image on an A100.

```sh
bash tianyi/models/realistic_vision_v5_1_novae/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v5_1_novae/bench.png
```

The run loaded the VAE included in the Diffusers snapshot. It generated 512 × 512 images in FP16 with 30 steps, guidance scale 5, EulerAncestralDiscreteScheduler and a CUDA random generator. The archived negative prompt is fixed in the configuration. [Published model](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/tree/1e9f017a7b1eaefb63a1900ea6c5953d2739fd21) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the text-to-image outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realistic_vision_v5_1_novae
```

The archived results give 80/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.75**. [GenEval protocol](../../../evaluation/geneval/README.md)
