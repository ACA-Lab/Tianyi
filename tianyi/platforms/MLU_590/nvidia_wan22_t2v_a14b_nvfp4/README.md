# NVIDIA Wan2.2 T2V A14B NVFP4 on MLU590

[NVIDIA’s NVFP4 release](https://huggingface.co/nvidia/Wan2.2-T2V-A14B-Diffusers-NVFP4/tree/ac69f2655787c3af65e1756d001303cd4a4daa46) stores the high- and low-noise experts of Wan2.2 in compressed form. The loader unpacks each pair of 4-bit weights and applies the block and tensor scales in FP32. Both experts run in BF16 on the MLU. The loader stages one expert at a time in the Hugging Face cache.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the checkpoint. The [A100 settings](../../../models/nvidia_wan22_t2v_a14b_nvfp4/config.json) produce 81 frames with 50 UniPC steps and guidance 5 at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MLU_590/nvidia_wan22_t2v_a14b_nvfp4/run.sh --prompt "a person swimming in the ocean" --seed 42 --output /outputs/nvidia_wan22_t2v_a14b_nvfp4/swimmer.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model nvidia_wan22_t2v_a14b_nvfp4
```

[VBench](../../../../evaluation/vbench_t2v) generates 15 clips with seeds 42–56 and reports the mean of 16 dimensions. Videos and scores are saved in `outputs/nvidia_wan22_t2v_a14b_nvfp4/vbench-t2v15-mlu590/`.
