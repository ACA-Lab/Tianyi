# Trinart Stable Diffusion v2 on MetaX C500

Trinart Stable Diffusion v2 generates anime-style images from text. It
uses the published FP16 pipeline and its PNDM scheduler at 512 × 512, with
50 steps and guidance scale 7.5.
[Published checkpoint](https://huggingface.co/naclbit/trinart_stable_diffusion_v2/tree/c32b10d4fab64b128794856d123675be761193b4)

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
weights from Hugging Face. C500 runs CLIP with causal attention and tiles the FP16 UNet projections.

```sh
bash tianyi/platforms/MUXI_C500/trinart_stable_diffusion_v2/run.sh \
  --prompt 'an anime illustration of a bench beneath cherry blossoms' --seed 42 \
  --output /outputs/trinart_stable_diffusion_v2/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model trinart_stable_diffusion_v2
```
