# Cool Japan Diffusion 2.1.0 on MLU590

[Cool Japan Diffusion](https://huggingface.co/aipicasso/cool-japan-diffusion-2-1-0) is a Stable Diffusion fine-tune for anime, manga and game illustrations.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from the repository root. The first call downloads the 2.1.0 weights and tokenizer from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/cool_japan_diffusion_2_1_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 \
    --output /outputs/cool_japan_diffusion_2_1_0/bench.png
```

The [model card](https://huggingface.co/aipicasso/cool-japan-diffusion-2-1-0/blob/7701952711bdd0823c159f04bf6ee8a147532442/README.md) supplies the Euler scheduler and negative prompt. Both devices use 50 steps, guidance 7.5 and the same CPU noise generator. The FP16 pipeline writes a 512 × 512 PNG to `outputs/cool_japan_diffusion_2_1_0/bench.png`.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs 80 single-object and 20 two-object prompts. The final score averages the two category accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cool_japan_diffusion_2_1_0
```
