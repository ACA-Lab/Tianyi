# EimisSemiRealistic v1.0 on MetaX C500

[EimisSemiRealistic](https://huggingface.co/eimiss/EimisSemiRealistic/tree/843b45bf38c9fb56a402fc2b6843a79feb8b2a8a)
is a Stable Diffusion 1.5 model for semi-realistic illustrations. It uses the
CLIP weights embedded in the checkpoint.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the checkpoint and pipeline configuration from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/eimis_semi_realistic/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The loader reads the FP16 checkpoint, then the K-Diffusion pipeline runs
the text encoder, denoiser and VAE in FP32. The author's preset uses 20
DPM++ 2S ancestral steps with Karras sigmas, guidance 8 and 896 × 768 output.
A CPU generator supplies the initial noise and the noise at each step.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The detector runs on CPU and reports the mean of the
single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model eimis_semi_realistic
```
