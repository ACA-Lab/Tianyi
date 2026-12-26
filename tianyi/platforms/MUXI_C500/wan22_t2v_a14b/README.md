# Wan2.2 T2V A14B on MetaX C500

[Wan2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers)
generates videos from text using separate high-noise and low-noise denoisers.
The [configuration](config.json) uses
TorchAO INT8 weights in groups of 128, BF16 computation and an FP32 VAE.
Each clip has 81 frames at 1280 × 720 and 16 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
the checkpoint from Hugging Face. For the first two high-noise calls of
each clip, C500 computes the patch projection on CPU to match A100
accumulation and rounds to BF16 before adding the bias.

```sh
bash tianyi/platforms/MUXI_C500/wan22_t2v_a14b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with
CPU seeds 42–56, 40 UniPC steps, guidance 4 for the high-noise denoiser
and guidance 3 for the low-noise denoiser.
The CPU evaluator averages the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_t2v_a14b
```
