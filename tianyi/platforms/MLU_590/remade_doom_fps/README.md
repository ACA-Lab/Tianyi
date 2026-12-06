# Remade Doom FPS on MLU590

Doom FPS is a text-to-video adapter for Wan2.1 T2V 14B that produces a first-person game aesthetic. The shared MLU590 image downloads the base model and adapter from Hugging Face, merges the adapter on the host, and shards the transformer across two MLU590 cards. It generates 33 frames at 480 × 320 and 8 fps with 12 UniPC steps, guidance 6 and shift 5. [Adapter](https://huggingface.co/Remade-AI/Doom-FPS/tree/7502cd4823b3ab3f8a499b7dd074f3d6561a9528) · [Base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

## Inference

Run from the repository root. Set `MLU_CARDS` to two available physical card indices. The example writes the clip to `outputs/remade_doom_fps/sample.mp4` with the default output mount.

```sh
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/remade_doom_fps/run.sh \
  --prompt 'a first-person view moving through a dim pixel-art corridor' \
  --seed 42 --output /outputs/remade_doom_fps/sample.mp4
```

## Evaluation

The evaluator generates one clip per frozen VBench prompt, checks that every clip has 33 decodable frames, and averages the 16 dimension scores. The archived MLU590 run scored **0.642408** on the 15-prompt subset. [VBench T2V protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
MLU_CARDS=0,1 python3 evaluation/vbench_t2v/evaluate_MLU590.py --model remade_doom_fps
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_doom_fps/vbench-t2v15-mlu590/`.
