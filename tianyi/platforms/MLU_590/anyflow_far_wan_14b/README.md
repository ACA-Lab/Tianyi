# AnyFlow FAR Wan 14B on MLU590

[NVIDIA AnyFlow FAR](https://github.com/NVlabs/AnyFlow) generates video in chunks. It reuses attention keys and values from earlier frames and takes four FlowMap steps per chunk. The [shared configuration](../../../models/anyflow_far_wan_14b/config.json) sets guidance to 1 and produces 81 frames at 832 × 480 and 16 fps.

## Inference

The first run downloads the [14B checkpoint](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-14B-Diffusers/tree/6207c4512a306d2a5a564df66b04a78668923740). Weights move from CPU memory to the MLU as each layer runs. The MLU computes attention in blocks of 512 queries. Rotary embeddings and scheduler updates use double precision on the CPU.

```sh
bash tianyi/platforms/MLU_590/anyflow_far_wan_14b/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) averages 16 dimensions across 15 prompts with seeds 42–56. Both platforms encode the videos with the AnyFlow demo’s Diffusers exporter. The mean scores were **0.717799** on MLU590 and **0.705666** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model anyflow_far_wan_14b
```
