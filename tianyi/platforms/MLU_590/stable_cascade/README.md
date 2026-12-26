# Stable Cascade on MLU590

Stable Cascade is a two-stage text-to-image model. The BF16 prior produces 1024 × 1024 image embeddings in 20 steps at guidance 4. The FP16 decoder uses those embeddings for 10 steps at guidance 0. Both stages use the same random stream, seeded once per prompt, and use model CPU offload on MLU590.

The inference launcher downloads the two pinned Hugging Face snapshots on first use. [Prior](https://huggingface.co/stabilityai/stable-cascade-prior/tree/7ca32c21c3b4d4e35bbb94fcfedfb4fa2259bd91) · [Decoder](https://huggingface.co/stabilityai/stable-cascade/tree/a89f66d459ae653e3b4d4f992a7c3789d0dc4d16) · [Generation settings](../../../models/stable_cascade/config.json)

```bash
bash tianyi/platforms/MLU_590/stable_cascade/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_cascade/bench.png
```

The 100-prompt GenEval run scored **0.775** on MLU590 and **0.800** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model stable_cascade
```
