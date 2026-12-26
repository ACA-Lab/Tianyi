# Show-1 Base on MetaX C500

[Show-1](https://github.com/showlab/Show-1) generates eight keyframes from a
prompt, interpolates them and upscales the video. The C500 entry point runs
the same [five FP16 stages](../../../models/show_1_sr1/config.json) as A100.
Each clip has 29 frames at 576 × 320 and 8 fps.

## Inference

Run from the repository root with the shared C500 image. Set `HF_TOKEN` to
a Hugging Face token with access to [DeepFloyd IF-II-L](https://huggingface.co/DeepFloyd/IF-II-L-v1.0).
The first run downloads all five checkpoints.

```sh
bash tianyi/platforms/MUXI_C500/show_1_base/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/show-1.mp4
```

## Evaluation

Generate one clip for each of the 15 [VBench prompts](../../../../evaluation/vbench_t2v/README.md)
and score all 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model show_1_base
```
