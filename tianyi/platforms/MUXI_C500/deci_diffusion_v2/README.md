# DeciDiffusion v2.0 on MetaX C500

DeciDiffusion v2.0 generates 512 × 512 images from text using a compact
FlexibleUNet. The C500 pipeline loads the [published weights](https://huggingface.co/Deci/DeciDiffusion-v2-0/tree/82c0da63edee713406247ce4dcdc847ac618fbd5)
in FP16. The author's Squeezed DPM scheduler uses 10 denoising steps for
a request of 16 steps, with guidance 7.5 and guidance rescale 0.8. The
pipeline samples the initial noise on CPU and runs the safety checker.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The first run downloads the pipeline and weights from
Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/deci_diffusion_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with seeds 42–141. The overall score averages the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model deci_diffusion_v2
```
