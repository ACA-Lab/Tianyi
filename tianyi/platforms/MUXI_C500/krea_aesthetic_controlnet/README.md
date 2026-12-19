# KREA Aesthetic ControlNet on MetaX C500

[KREA Aesthetic ControlNet](https://huggingface.co/krea/aesthetic-controlnet)
guides Stable Diffusion 2.1 with edges from the author's `krea.jpg`. The
[author's example](https://huggingface.co/krea/aesthetic-controlnet#diffusers)
applies Canny thresholds 100 and 200 before resizing the condition.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Copy the
[shared A100 lookup table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz`. The runner downloads the model and conditioning
image from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/krea_aesthetic_controlnet/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [A100 configuration](../../../models/krea_aesthetic_controlnet/config.json)
sets the output to 768 × 768, guidance to 4 and ControlNet strength to 1.
The FP16 pipeline uses the same random stream for the initial latent and
all 20 Euler ancestral steps.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the same condition
for all 553 prompts with seeds 42–594 and averages six category scores.
For the paired A100 run, use this module's `load_pipeline` with native
PyTorch sampling. Both runs use eager CLIP attention and extract edges
at 1024 × 1024. The older A100 runner resizes the image before Canny.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_aesthetic_controlnet --full
```
