# FLUX Claude Monet LoRA on MLU590

This LoRA gives FLUX.1-dev images a Claude Monet painting style. It uses BF16,
1024 × 1024 images, 28 FlowMatch Euler steps and guidance 3.5. Include
`claude monet` in the prompt to activate the style. [Model card](https://huggingface.co/openfree/claude-monet/blob/41ba142d73894bccfb630f863414107205ac6bf7/README.md)

## Inference

```sh
bash tianyi/platforms/MLU_590/openfree_flux_claude_monet/run.sh --prompt 'a garden pond with water lilies claude monet' --seed 42 --output /outputs/pond.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_claude_monet
```

The benchmark appends the trigger to the first 100 GenEval prompts and scores
the images against their original labels. [GenEval protocol](../../../../evaluation/geneval/README.md)
