# Animov 0.1.1 on MUXI C500

[Animov 0.1.1](https://huggingface.co/strangeman3107/animov-0.1.1) is a ModelScope text-to-video checkpoint fine-tuned for anime clips. The launcher downloads the FP16 weights from Hugging Face and uses the [A100 sampling settings](../../../models/animov_0_1_1/config.json). C500 runs CLIP with eager attention to preserve its causal mask and uses MACA's A100-compatible random stream for the initial noise.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the allocated card. The command writes eight 256 × 256 frames at 8 fps to `outputs/animov/swimmer.mp4`.

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/animov_0_1_1/run.sh \
    --prompt "a person swimming in the ocean" --seed 42 --output /outputs/animov/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/) uses 15 prompts with seeds 42 through 56. Both platforms use 15 DDIM steps and guidance 7.5. The score is the mean of 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animov_0_1_1
```
