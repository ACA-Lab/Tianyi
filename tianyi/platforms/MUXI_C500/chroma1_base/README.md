# Chroma1 Base on MetaX C500

[Chroma1 Base](https://huggingface.co/lodestones/Chroma1-Base) generates images
from text. One C500 holds the T5 encoder, transformer and VAE in FP16.
The [A100 configuration](../../../models/chroma1_base/config.json) sets the
output to 512 × 512 with 50 FlowMatch Euler steps, beta sigmas and guidance 7.5.

## Inference

[Build the shared image](../README.md#setup) and select one C500.
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/chroma1_base/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42–141. The evaluator averages single-object and two-object
accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma1_base
```
