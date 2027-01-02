# TrinArt Stable Diffusion on MetaX C500

The original [TrinArt model card](https://huggingface.co/naclbit/trinart_stable_diffusion/tree/d3ecfe69d927901ac2ec48c9de61da01fec4b327)
points to [TrinArt Characters 19.2M](https://huggingface.co/naclbit/trinart_characters_19.2m_stable_diffusion_v1/tree/8c75dc1b13814f23c5b42faee86dcd880767d26b)
for anime-style image generation. This entry uses the [A100 settings](../../../models/trinart_cuda_successor/config.json)
with GPU seeds and a fixed negative prompt. It generates 512 × 512 images in
FP16 with 50 PNDM steps and guidance 7.5.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node. The shared C500 image
downloads the pinned checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/trinart_cuda_successor/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/trinart_cuda_successor/bench.png
```

C500 uses fixed FP16 blocks for the UNet time embeddings, attention and
feed-forward projections.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. GenEval averages the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model trinart_cuda_successor
```
