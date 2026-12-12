# Shakker FLUX Vector Journey on MLU590

[Vector Journey](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Vector-Journey/tree/69d86c16cd87008cd1c4c15ba8a6307375672539) is a FLUX.1-dev LoRA for illustrations with flat colors and realistic details. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face. The launcher appends the author’s trigger phrase `artistic style blends reality and illustration elements.` to each prompt.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) first. Both platforms use the [same settings](../../../models/shakker_flux_vector_journey/config.json). A single MLU590 runs the BF16 pipeline with the LoRA fused at scale 1.0, generating a 768 × 1024 image in 24 FlowMatch Euler steps with guidance 3.5.

```sh
bash tianyi/platforms/MLU_590/shakker_flux_vector_journey/run.sh \
    --prompt 'a yellow tram climbing a steep street at sunset' --seed 42 --output /outputs/vector_journey.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts and CPU seeds 42–141. It averages the single-object and two-object accuracies and writes the results to `outputs/shakker_flux_vector_journey/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_vector_journey
```
