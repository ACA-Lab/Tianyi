# Lightricks LTX-Video 0.9.1 on MetaX C500

LTX-Video generates short clips from text. This entry uses the [Lightricks checkpoint](https://huggingface.co/Lightricks/LTX-Video-0.9.1/tree/0dfb9a9b26f48256bbafc4e9fa337445ff76dc1c) and the A100 sampling configuration. It generates 161 frames at 704 × 480 in 50 steps with BF16 weights, model CPU offload and tiled VAE decoding. The output plays at 24 fps.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared image and select a card. Run from the repository root. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ltx_video_091/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

Generate one clip for each of the 15 [VBench prompts](../../../../evaluation/vbench_t2v/README.md) and score all 16 dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_video_091
```
