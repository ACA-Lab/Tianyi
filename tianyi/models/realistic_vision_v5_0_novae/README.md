# Realistic Vision V5.0 noVAE

Generate a single image on an A100.

```sh
bash tianyi/models/realistic_vision_v5_0_novae/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v5_0_novae/bench.png
```

The run loaded the separately published sd-vae-ft-mse VAE. It generated 512 × 512 images in FP16 with 30 steps, guidance scale 5, EulerAncestralDiscreteScheduler and a CUDA random generator. The archived negative prompt is fixed in the configuration. [Published model](https://huggingface.co/SG161222/Realistic_Vision_V5.0_noVAE/tree/1cc441aa09ff39008d47357101a3d4bea46c9d2e) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the text-to-image outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realistic_vision_v5_0_novae
```

The archived results give 79/80 correct single-object prompts and 11/20 correct two-object prompts. The mean of the two category accuracies is **0.76875**. [GenEval protocol](../../../evaluation/geneval/README.md)
