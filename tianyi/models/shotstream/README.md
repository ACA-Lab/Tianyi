# ShotStream

The author's causal sampler runs on one A100 with the merged ShotStream
checkpoint and Wan2.1-T2V-1.3B. It generates one 832 × 480 shot of 81 frames
at 16 fps in BF16, using the original four denoising timesteps. The launcher
downloads both weight sets from Hugging Face.

```bash
bash tianyi/models/shotstream/run.sh --prompt "A person swimming in the ocean." \
    --seed 42 --output outputs/swimming.mp4
python3 -m evaluation.vbench_t2v.evaluate --model shotstream
```

Run `M001020-shotstream-t2v15-20261125` scored **0.642734** over the 16
VBench dimensions on the [15-prompt subset](../../../evaluation/vbench_t2v/README.md).
Each prompt is encoded as one shot with an empty global caption.

[Author code](https://github.com/KlingAIResearch/ShotStream/tree/c6a11719ee8ac203ee20afc27056446fe25cef86) · [Weights](https://huggingface.co/KlingTeam/ShotStream/tree/5e5e9fce0112e4bec5f5990c0615702509e9e72f)
