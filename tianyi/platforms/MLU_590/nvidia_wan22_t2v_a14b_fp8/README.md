# NVIDIA Wan2.2 T2V A14B FP8 on MLU590

[NVIDIA’s FP8 release](https://huggingface.co/nvidia/Wan2.2-T2V-A14B-Diffusers-FP8/tree/e687a84fbbd5bc3614753d436de8a9eb78e2043e) stores the high- and low-noise experts of Wan2.2 in compressed form. The loader multiplies each FP8 weight by its stored scale before casting to BF16. Both experts run in BF16 on the MLU. The loader stages one expert at a time in the Hugging Face cache.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the checkpoint. The [A100 settings](../../../models/nvidia_wan22_t2v_a14b_fp8/config.json) produce 17 frames with 40 UniPC steps, guidance 4 and tiled VAE decoding at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MLU_590/nvidia_wan22_t2v_a14b_fp8/run.sh --prompt "a person swimming in the ocean" --seed 42 --output /outputs/nvidia_wan22_t2v_a14b_fp8/swimmer.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model nvidia_wan22_t2v_a14b_fp8
```

[VBench](../../../../evaluation/vbench_t2v) generates 15 clips with seeds 42–56 and reports the mean of 16 dimensions. Videos and scores are saved in `outputs/nvidia_wan22_t2v_a14b_fp8/vbench-t2v15-mlu590/`.
