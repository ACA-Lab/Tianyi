# Shuttle Jaguar on MetaX C500

[Shuttle Jaguar](https://huggingface.co/shuttleai/shuttle-jaguar) generates images
from text. The [A100 pipeline](../../../models/shuttle_jaguar/infer.py) places
the FP16 denoiser and FP32 VAE on the first card, CLIP on the second, and T5
on the third. The C500 entry uses PyTorch attention.

## Inference

Build the [shared image](../README.md#setup) and set `MUXI_RENDER_DEVICES`
to [three assigned render nodes](../README.md#multiple-gpus) in that order.
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shuttle_jaguar/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The pipeline generates a 512 × 512 image in 50 steps with guidance 7.5,
a CPU generator and a 512-token limit for T5.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) with the same three
cards. The CPU evaluator averages the single-object and two-object accuracies
over the first 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shuttle_jaguar
```
