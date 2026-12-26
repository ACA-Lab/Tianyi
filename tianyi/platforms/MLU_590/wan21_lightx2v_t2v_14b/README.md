# Wan2.1 T2V 14B on MLU590

Wan2.1 T2V 14B generates video from text. The shared image downloads the native checkpoint from Hugging Face and runs the BF16 sampler in LightX2V on one MLU590. Transformer blocks move from host memory to the MLU as needed. The sampler uses 50 steps with guidance 5 and shift 5, then writes an 832 × 480 MP4 with 81 frames at 16 fps. [Checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

## Inference

Run from the repository root. The video is saved under the default `outputs` mount.

```sh
bash tianyi/platforms/MLU_590/wan21_lightx2v_t2v_14b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/wan21_lightx2v_t2v_14b/sample.mp4
```

## Evaluation

The evaluator uses the 15 fixed VBench prompts. Background consistency, aesthetic quality and appearance style run on MLU. The other 13 dimensions run on CPU in the same image. The archived mean across all 16 dimensions was **0.690737**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_lightx2v_t2v_14b
```

Videos and `vbench_metrics.json` are saved under `outputs/wan21_lightx2v_t2v_14b/vbench-t2v15-mlu590/`.
