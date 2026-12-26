# Self-Forcing DMD on MLU590

[Self-Forcing](https://github.com/guandeh17/Self-Forcing) generates a video one block at a time. Each block uses the preceding frames as context. The [shared configuration](../../../models/self_forcing_dmd/config.json) pins the [DMD checkpoint](https://huggingface.co/gdhe17/Self-Forcing) and [Wan 2.1 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) files downloaded from Hugging Face.

## Inference

For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with CUDA 12.4. Share `$HF_HOME/tianyi/a100-sincos` with the MLU host. The sampler uses these tables and the seed to generate the initial noise and the noise between denoising steps.

```sh
bash tianyi/platforms/MLU_590/self_forcing_dmd/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swim.mp4
```

One MLU590 runs seven blocks in BF16 with four steps per block. The CPU handles double-precision position and time embeddings and flow conversion. The output has 81 frames at 832 × 480 and 16 fps.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model self_forcing_dmd
```

The [VBench runner](../../../../evaluation/vbench_t2v/README.md) generates 15 videos with seeds 42–56 and scores them on CPU. The mean across 16 dimensions was **0.737639** on MLU590 and **0.740359** on A100.
