# AniMix on MetaX C500

[AniMix](https://huggingface.co/OedoSoldier/animix) is a Stable Diffusion 1.5 checkpoint for anime-style illustrations. The preset uses the OrangeMix VAE and the EasyNegative and badhandv4 embeddings.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the checkpoint, VAE, embeddings and SD 1.5 configuration from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/animix/run.sh \
  --prompt 'an anime illustration of a street lined with cherry trees' --seed 42 \
  --output /outputs/animix/cherry_trees.png
```

The FP16 pipeline generates a 576 × 768 image with 20 DPM++ 2M Karras steps, guidance 7 and CLIP skip 1.

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md) with CPU seeds 42–141. The detector runs on C500 and reports the mean of the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animix
```
