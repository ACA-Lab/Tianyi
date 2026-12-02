# Voxel Art Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/voxel_art_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/voxel_art_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 25 steps, guidance scale 7.5, PNDMScheduler and a CUDA random generator for 512 × 512 images. [Published model](https://huggingface.co/Fictiverse/Stable_Diffusion_VoxelArt_Model/tree/47f35015959bdb77e6057125c577cbdaae60c87c) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model voxel_art_diffusion
```

The archived results give 78/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.6125**. [GenEval protocol](../../../evaluation/geneval/README.md)
