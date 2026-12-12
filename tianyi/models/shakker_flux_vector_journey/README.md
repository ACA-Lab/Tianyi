# Shakker FLUX Vector Journey

[Vector Journey](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Vector-Journey/tree/69d86c16cd87008cd1c4c15ba8a6307375672539) is a FLUX.1-dev LoRA for illustrations with flat colors and realistic details. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face. The launcher appends the author’s trigger phrase `artistic style blends reality and illustration elements.` to each prompt.

## Inference

The [author's settings](config.json) fuse the LoRA at scale 1.0. One A100 runs the BF16 pipeline at 768 × 1024 with 24 FlowMatch Euler steps and guidance 3.5.

```sh
bash tianyi/models/shakker_flux_vector_journey/run.sh \
    --prompt 'a yellow tram climbing a steep street at sunset' --seed 42 --output /outputs/vector_journey.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) generates one image for each of the first 100 prompts using CPU seeds 42–141. It averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_vector_journey
```
