# AltDiffusion-m9 on MetaX C500

[AltDiffusion-m9](https://huggingface.co/BAAI/AltDiffusion-m9) generates
images from prompts in nine languages. The C500 runner loads the same FP16
weights and safety checker as the [A100 runner](../../../models/alt_diffusion_m9).
It uses 25 PNDM steps, guidance 7.5 and a 512 × 512 output.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Copy the shared
[A100 lookup table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz` for matching initial noise. The first run downloads
the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/alt_diffusion_m9/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates the first
100 images with seeds 42–141. The CPU evaluator averages the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model alt_diffusion_m9
```
