# FLUX President PJH LoRA on MLU590

This LoRA adds the likeness of former South Korean president Park Chung-hee to FLUX.1-dev. Include `president_PJH` in the prompt. The preset uses BF16, 1024 × 1024 images, 28 FlowMatch Euler steps and guidance 3.5. [Model card](https://huggingface.co/openfree/president-pjh/blob/6d920653a67f57dd8d3203de4f311a2f5a18e865/README.md)

## Inference

```sh
bash tianyi/platforms/MLU_590/openfree_flux_president_pjh/run.sh \
    --prompt 'A person in a bustling cafe president_PJH' --seed 42 --output /outputs/sample.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_president_pjh
```

The evaluator appends the trigger to the first 100 GenEval prompts. It uses seeds 42–141 and scores the images against the original labels.
