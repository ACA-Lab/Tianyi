# Cornflower v7 on MetaX C500

Cornflower v7 is a Stable Diffusion 1.5 model for anime illustrations. The shared inference code loads the published Hypernetwork and six textual inversion embeddings. C500 and A100 use FP16, 640 × 960 output, 20 DPM2 Ancestral Karras steps, guidance 7.0, CLIP skip 2, and the author's ancestral noise seed offset of 31337. On C500, the affected UNet convolutions use FP32 accumulation and return FP16 activations.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model, Hypernetwork, and embeddings on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights and author settings](https://huggingface.co/Toooajk/Cornflower_v7/tree/19b16123e55ddac20562e551f355a72926c189e6)

```sh
bash tianyi/platforms/MUXI_C500/cornflower_v7/run.sh \
  --prompt 'Cornflower, an anime illustration of a blue flower field' --seed 42 --output /outputs/cornflower.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.58125** on C500 and **0.58750** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cornflower_v7
```
