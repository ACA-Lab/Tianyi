# Realistic Vision V6.0 B1 noVAE

Generate a single image on an A100.

```sh
bash tianyi/models/realistic_vision_v6_0_b1_novae/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v6_0_b1_novae/bench.png
```

The run loaded the separately published sd-vae-ft-mse VAE. It generated 512 × 512 images in FP16 with 32 steps, guidance scale 7, DPMSolverMultistepScheduler and a CUDA random generator. The archived negative prompt is fixed in the configuration. [Published model](https://huggingface.co/SG161222/Realistic_Vision_V6.0_B1_noVAE/tree/9a857a696b9aabbf509073e0aa55ec8200b6ef7d) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the text-to-image outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realistic_vision_v6_0_b1_novae
```

The archived results give 78/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.6875**. [GenEval protocol](../../../evaluation/geneval/README.md)
