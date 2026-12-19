# Allegro T2V 40×720p on MLU590

[Allegro](https://huggingface.co/rhymes-ai/Allegro-T2V-40x720P/tree/f59ab0f7ca06f45f7f8075e430f71e310b11b1fe) turns a caption into a 40-frame video at 1280 × 720 and 15 fps. The MLU embeds the tokens, denoises in BF16 and decodes with a tiled FP32 VAE. The CPU runs the 24 T5 blocks to match the A100 rounding order.

## Inference

Use the shared math tables in `$HF_HOME/tianyi/a100-ernie`. If the cache is empty, run this once on an A100 with PyTorch 2.6.0+cu124 and share the directory with the MLU host.

```sh
python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py
```

The first run downloads the checkpoint from Hugging Face. Both platforms use the [same settings](../../../models/allegro_t2v_40x720p/config.json), including 100 Euler ancestral steps, guidance 7.5 and a CPU generator.

```sh
bash tianyi/platforms/MLU_590/allegro_t2v_40x720p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/allegro_t2v_40x720p/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates one clip for each of 15 prompts with seeds 42–56. The CPU scorer averages 16 dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model allegro_t2v_40x720p
```
