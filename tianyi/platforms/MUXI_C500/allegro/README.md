# Allegro on MetaX C500

[Allegro](https://huggingface.co/rhymes-ai/Allegro) generates 88 frames of 1280 × 720 video at 15 fps from a text prompt. The runner downloads the checkpoint on first use and reads the [A100 settings](../../../models/allegro/config.json). T5 and the transformer run in BF16. The tiled VAE decodes in FP32.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the selected card's render node. The example uses 100 Euler Ancestral steps and guidance 7.5. It writes `outputs/allegro/swimmer.mp4`.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/allegro/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/allegro/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/) generates one clip for each of 15 prompts with GPU seeds 42 through 56. The evaluator scores all 16 dimensions on CPU and reports their mean.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model allegro
```
