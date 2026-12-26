# Voxel Art Diffusion on MLU590

[Voxel Art Diffusion](https://huggingface.co/Fictiverse/Stable_Diffusion_VoxelArt_Model) generates voxel-style images from text. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/voxel_art_diffusion/config.json) with A100. It generates 512 × 512 images in FP16 with 25 PNDM steps and guidance 7.5.

## Inference

To reproduce the A100 initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. Run from the repository root. The first launch downloads the model from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/voxel_art_diffusion/run.sh \
    --prompt 'a voxel art castle on a small island' --seed 42 \
    --output /outputs/voxel_art_diffusion/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.58750** on MLU590 and **0.61250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model voxel_art_diffusion
```
