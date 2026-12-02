# Stable Cascade

The archived A100 run used the released BF16 variants with model CPU offload. The BF16 prior generated image embeddings at 1024 × 1024 in 20 steps at guidance scale 4. The FP16 decoder then used those embeddings for 10 steps at guidance scale 0. Both stages shared PyTorch's default random stream seeded once per prompt. [Prior release](https://huggingface.co/stabilityai/stable-cascade-prior/tree/7ca32c21c3b4d4e35bbb94fcfedfb4fa2259bd91) · [Decoder release](https://huggingface.co/stabilityai/stable-cascade/tree/a89f66d459ae653e3b4d4f992a7c3789d0dc4d16) · [Generation settings](config.json)

```bash
bash tianyi/models/stable_cascade/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/stable_cascade/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.8**, with 80 of 80 single-object prompts and 12 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model stable_cascade
```
