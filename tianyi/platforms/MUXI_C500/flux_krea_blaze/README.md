# FLUX Krea BLAZE on MetaX C500

[MintLab's two-stage workflow](https://huggingface.co/MintLab/FLUX-Krea-BLAZE/tree/da71eb70d559ac270634bb4258735e0f5364cb6c)
starts at 960 × 544. After four UniPC steps, it decodes the image, doubles
its size, encodes it again and injects noise. The last four steps produce a
1920 × 1088 image. Both stages use guidance 2 with the `sgm_uniform` schedule.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher
downloads the FP8 model from Hugging Face and the text encoders and VAE
from ModelScope. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/flux_krea_blaze/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100
prompts with seeds 42–141. Each prompt uses the same seed for the initial
noise and the noise added after upscaling.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_krea_blaze
```
