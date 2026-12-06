# Cool Japan Diffusion 2.1.0 on MetaX C500

Cool Japan Diffusion generates images from text and was fine-tuned from Stable Diffusion 2.1. The runner downloads the published Diffusers checkpoint and uses the [A100 inference settings](../../../models/cool_japan_diffusion_2_1_0/config.json). It generates 512 × 512 images in FP16 with PNDM, 25 steps, and guidance scale 7. C500 uses the A100 Philox initial draw and passes CLIP's triangular attention mask through SDPA's causal flag.

## Inference

Use the [shared C500 image](../../../../dockerfiles/README.md).

```sh
bash tianyi/platforms/MUXI_C500/cool_japan_diffusion_2_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cool_japan_diffusion_2_1_0/bench.png
```

## Evaluation

Run the same 100 prompts and seeds as the [A100 GenEval run](../../../models/cool_japan_diffusion_2_1_0/README.md).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cool_japan_diffusion_2_1_0
```

The accepted C500 score is 0.43125. The A100 score is 0.45. Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompt set and detector weights.
