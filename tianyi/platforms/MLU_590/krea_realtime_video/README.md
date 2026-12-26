# Krea Realtime Video on MLU590

[Krea Realtime Video](https://huggingface.co/krea/krea-realtime-video/tree/6b5d204f9d14c3c3a59608e49d1da7fad90daf8d) generates a clip in nine consecutive blocks. The first run downloads Krea's transformer and the [Wan 2.1 text encoder and VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers) from Hugging Face.

## Inference

```sh
bash tianyi/platforms/MLU_590/krea_realtime_video/run.sh \
  --prompt "a person swimming in ocean" --seed 42 \
  --output /outputs/krea_realtime_video/sample.mp4
```

One MLU590 runs the BF16 transformer four layers at a time and decodes with the FP16 VAE. The CPU holds the weights between calls and handles double-precision rotary embeddings and scheduler arithmetic. The [shared sampler](../../../models/krea_realtime_video/infer.py) takes six steps per block and writes 105 frames at 832 × 480 and 24 fps.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model krea_realtime_video
```

[VBench](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts and seeds 42–56 as A100. CLIP runs on MLU590 and the other scorers run on CPU. The mean across 16 dimensions was **0.736183** on MLU590 and **0.736755** on A100.
