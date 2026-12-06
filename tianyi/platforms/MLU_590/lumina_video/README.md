# Lumina-Video f24R960 on MLU590

Lumina-Video generates a video from a text prompt. The first MLU590 runs the BF16 DiT and Gemma text encoder. The second runs the CogVideoX VAE with 256-pixel tiles and one-quarter overlap. The default preset saves 96 frames at 1248 × 704 and 24 fps. [Model checkpoint](https://huggingface.co/Alpha-VLLM/Lumina-Video-f24R960/tree/233fed1320ad44962eae54205baf20c70a92386b)

## Inference

The shared image downloads all three checkpoints from pinned Hugging Face revisions. Set `HF_TOKEN` to a token with access to Gemma. `MLU_CARDS` selects the two physical cards in ascending order and defaults to `0,1`. [Gemma access](https://huggingface.co/google/gemma-2-2b)

```sh
bash tianyi/platforms/MLU_590/lumina_video/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/lumina_video/swimmer.mp4
```

## Evaluation

VBench generates 15 clips and averages 16 scoring dimensions. Use `MLU_CARD` to select the scoring card. The archived mean was **0.779286**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model lumina_video
```
