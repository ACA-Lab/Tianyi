# Allegro on MLU590

[Allegro](https://huggingface.co/rhymes-ai/Allegro/tree/c1b9207bb5cb79e2aa08f3d139c17d26c0de55b6) turns a prompt into 88 frames at 1280 × 720 and 15 fps. The T5 encoder and transformer run in BF16, and the tiled VAE decodes in FP32. Layers move onto the MLU as needed.

## Inference

The first run downloads the checkpoint from Hugging Face. The [shared settings](../../../models/allegro/config.json) keep the prompt unchanged and use 100 Euler ancestral steps at guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/allegro/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/allegro/swimmer.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model allegro
```

[VBench](../../../../evaluation/vbench_t2v) uses 15 prompts with seeds 42–56 and averages 16 dimensions. The clips and scores are saved in `outputs/allegro/vbench-t2v15-mlu590/`.
