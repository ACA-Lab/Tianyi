# TrinArt Characters 19.2M

Generate a single image on an A100.

```sh
bash tianyi/models/trinart_characters/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/trinart_characters/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/naclbit/trinart_characters_19.2m_stable_diffusion_v1/tree/8c75dc1b13814f23c5b42faee86dcd880767d26b) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model trinart_characters
```

The archived results give 65/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.63125**. [GenEval protocol](../../../evaluation/geneval/README.md)
