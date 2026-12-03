# Wan2.2 T2V-A14B Native

The publisher’s two-expert WanT2V implementation runs across five 40 GB A100s with DiT FSDP and Ulysses sequence parallelism. UMT5 stays on CPU. Both denoisers use BF16 autocast. The archived memory patch releases the high-noise expert at the handoff, so each prompt constructs fresh experts. The launcher uses PyTorch 2.5.1 and FlashAttention 2.7.3. [Checkpoint](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B/tree/c8c270b13ee05bfa474194ac9fb07a5868a97cea) · [Publisher’s code](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff)

The native UniPC sampler uses 40 steps, shift 12 and guidance 3 and 4. Each output contains 17 frames at 832 × 480 and 16 fps. [Inference settings](config.json)

```sh
GPU_ID=0,1,2,3,4 bash tianyi/models/wan22_t2v_a14b_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_t2v_a14b_native/swimming.mp4
```

The archived A100 run decoded all 15 videos. The mean over the 16 VBench dimensions was **0.659566**. The evaluation launcher uses the listed GPUs for inference and the first GPU for scoring. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
GPU_ID=0,1,2,3,4 python3 evaluation/vbench_t2v/evaluate.py --model wan22_t2v_a14b_native
```
