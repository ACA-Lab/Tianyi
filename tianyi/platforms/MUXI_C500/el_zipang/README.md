# El Zipang on MetaX C500

El Zipang is a merged Stable Diffusion 1.5 checkpoint for text-to-image generation. C500 and A100 share the pruned FP16 checkpoint, CLIP text encoder, Stable Diffusion 1.5 tokenizer, and FP32 VAE decoding. Both use 512 × 512 images, 50 DDIM steps, guidance 7.5, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/deadman44/SD_Photoreal_Merged_Models/tree/404c2b825a9e054aee9b46af636bd8eb706996f1)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint and its dependencies from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/el_zipang/run.sh \
  --prompt 'a portrait in soft evening light' --seed 42 --output /outputs/portrait.png
```

## Evaluation

The C500 and A100 acceptance runs both scored **0.80000** on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model el_zipang
```
