# WavyFusion on MetaX C500

WavyFusion is a fine-tuned Stable Diffusion model for text-to-image
generation. The C500 launcher shares the A100 inference code and uses
the same FP16 text encoder, U-Net and VAE. Both platforms use 512 × 512
output, 50 PNDM steps, guidance 7.5 and a CPU noise generator.
[Published checkpoint](https://huggingface.co/wavymulder/wavyfusion/tree/32abe8d6dd1f6eede50f76cbd9487037edbd7c08)

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
weights from Hugging Face. The launcher uses fixed FP16 blocks for the UNet projections.

```sh
bash tianyi/platforms/MUXI_C500/wavyfusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/wavyfusion/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wavyfusion
```
