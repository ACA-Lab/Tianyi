# FHDR FLUX on MetaX C500

[FHDR](https://huggingface.co/kpsss34/FHDR_Uncensored/tree/c18209de1387d7de8c0b34e13f6c536e5b469d3d) is a FLUX checkpoint
for generating images from text. The runner downloads the Diffusers weights
from Hugging Face and offloads idle components to the CPU.

## Inference

Follow the [C500 setup](../README.md#setup). Accept the FHDR terms on
Hugging Face and set `HF_TOKEN` to a read token for that account before
running inference or evaluation.

```sh
bash tianyi/platforms/MUXI_C500/fhdr_flux/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with CPU seeds 42–141. For a paired A100 run, use this runner's
[configuration](config.json) on both platforms. It follows the author's
example with BF16 throughout, 1024 × 1024 images, 40 steps, guidance 4.0
and a 512-token limit.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fhdr_flux
```
