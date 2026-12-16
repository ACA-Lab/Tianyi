# AnyFlow FAR Wan 1.3B on MLU590

[NVIDIA AnyFlow FAR](https://github.com/NVlabs/AnyFlow/tree/bf9195aa04b708a8cd9a7e742bb03265ec3a6c29) generates video in chunks. Each chunk uses four FlowMap steps and reuses the attention keys and values from earlier frames. The [A100 configuration](../../../models/anyflow_far_wan_13b/config.json) produces 81 frames at 832 × 480 and 16 fps with guidance 1.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [checkpoint](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers/tree/915af337434035df8545797ecc910d79fa78cf29). The text encoder, transformer and VAE run on the MLU. Rotary embeddings and FlowMap updates use double precision on the CPU.

```sh
bash tianyi/platforms/MLU_590/anyflow_far_wan_13b/run.sh \
    --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on the CPU. The mean across 16 dimensions was **0.719884** on MLU590 and **0.721789** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model anyflow_far_wan_13b
```
