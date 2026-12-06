# Remade Pixar on MLU590

Pixar is a text-to-video adapter for Wan2.1 T2V 14B that produces a stylized 3D animation look. The shared MLU590 image downloads the base model and adapter from Hugging Face, merges the adapter on the host, and shards the transformer across two MLU590 cards. It generates 33 frames at 480 × 320 and 8 fps with 12 UniPC steps, guidance 6 and shift 5. [Adapter](https://huggingface.co/Remade-AI/Pixar/tree/2230a5b8d42b0b506e24cc4e2969f4f1c5d8aa15) · [Base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

## Inference

Run from the repository root. Set `MLU_CARDS` to two available physical card indices. The example writes the clip to `outputs/remade_pixar/sample.mp4` with the default output mount.

```sh
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/remade_pixar/run.sh \
  --prompt 'a tiny robot exploring a colorful garden in morning light' \
  --seed 42 --output /outputs/remade_pixar/sample.mp4
```

## Evaluation

The evaluator generates one clip per frozen VBench prompt, checks that every clip has 33 decodable frames, and averages the 16 dimension scores. The archived MLU590 run scored **0.653501** on the 15-prompt subset. [VBench T2V protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
MLU_CARDS=0,1 python3 evaluation/vbench_t2v/evaluate_MLU590.py --model remade_pixar
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_pixar/vbench-t2v15-mlu590/`.
