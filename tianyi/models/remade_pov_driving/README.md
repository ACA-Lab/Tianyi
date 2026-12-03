# Remade POV Driving

Generate from text with the native Wan2.1 T2V 14B pipeline. Two A100s shard the transformer with FSDP after applying the LoRA on CPU. T5 runs on CPU and the transformer uses BF16 PyTorch scaled dot-product attention. All 400 adapter pairs matched the text-to-video transformer. [Adapter](https://huggingface.co/Remade-AI/POV-Driving/tree/9d4a1cb9c1fea3f701ed48322e5c5bb8ab734960) · [Base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4) · [Wan2.1 source](https://github.com/Wan-Video/Wan2.1/tree/9737cba9c1c3c4d04b33fcad41c111989865d315)

```sh
GPU_ID=0,1 bash tianyi/models/remade_pov_driving/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/remade_pov_driving/sample.mp4
```

Run `M001717-pov-driving-t2v15-20261125` generated 29 frames at 480 × 320 and 16 fps, with 30 DPM++ steps, guidance 6 and shift 5. The 15 frozen prompts were passed verbatim with seeds 42–56. All 15 videos decoded. The equal-weight mean across 16 VBench dimensions was **0.6726865853034278**, with one or two samples per dimension. [Generation settings](config.json) · [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
GPU_ID=0,1 python3 evaluation/vbench_t2v/evaluate.py --model remade_pov_driving
```
