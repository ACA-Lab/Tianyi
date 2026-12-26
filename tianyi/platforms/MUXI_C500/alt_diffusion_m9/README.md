# AltDiffusion-m9 on MetaX C500

[AltDiffusion-m9](https://huggingface.co/BAAI/AltDiffusion-m9) generates
images from prompts in nine languages. The C500 runner loads the same FP16
weights and safety checker as the [A100 runner](../../../models/alt_diffusion_m9).
It runs 25 DPM-Solver++ steps at 512 × 512 with guidance 7.5. A seeded
CPU generator supplies the initial noise.

## Inference

Build the [shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE`
to the assigned render node. The first run downloads the checkpoint from
Hugging Face.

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
