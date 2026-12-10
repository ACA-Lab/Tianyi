# Lumina-Video f24R960 on MetaX C500

Lumina-Video generates video from a text prompt. The f24F96R960 preset uses
70 sampling steps and produces 96 frames at 1248 × 704 and 24 fps. The C500
launcher uses BF16 and runs the denoiser and tiled VAE on one card in sequence.
[Author source](https://github.com/Alpha-VLLM/Lumina-Video/tree/1910f80b11366c0bfb754b0c781068aae875c28e)
· [Model weights](https://huggingface.co/Alpha-VLLM/Lumina-Video-f24R960/tree/233fed1320ad44962eae54205baf20c70a92386b)

Build the shared C500 image from the repository root. Accept the
[Gemma access terms](https://huggingface.co/google/gemma-2-2b) and set
`HF_TOKEN` before the first run so the launcher can download the encoder.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/lumina_video/run.sh \
  --prompt 'A small sailboat crosses a lake at sunrise' --seed 42 \
  --output /outputs/lumina-video.mp4
```

Evaluate on the same 15 prompts and seeds used on A100. The evaluator checks
all 96 frames and scores the 16 VBench dimensions.
[VBench setup](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model lumina_video
```
