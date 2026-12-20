# Allegro T2V 40×720p on MetaX C500

[Allegro](https://huggingface.co/rhymes-ai/Allegro-T2V-40x720P) turns a text prompt into 40 frames at 1280 × 720 and 15 fps. The runner downloads the model from Hugging Face and uses the [A100 settings](../../../models/allegro_t2v_40x720p/config.json). The transformer and T5 encoder run in BF16, and the tiled VAE decodes in FP32. C500 synchronizes after each transformer block.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The example writes `outputs/allegro/swimmer.mp4`.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/allegro_t2v_40x720p/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/allegro/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/) uses 15 prompts and CPU seeds 42 through 56. Both platforms clean the captions with Beautiful Soup and ftfy before running 100 Euler Ancestral steps with guidance 7.5.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model allegro_t2v_40x720p
```
