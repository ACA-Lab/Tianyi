# Lowpoly World on MLU590

[Lowpoly World](https://huggingface.co/MirageML/lowpoly-world/tree/23274b1345db057c77752f50700d132282491591) generates low-poly illustrations from text. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

The [sampling settings](../../../models/lowpoly_world/config.json) generate a 512 × 512 image with 50 PNDM steps and guidance 7.5. The text encoder, UNet and VAE run in FP16 on one MLU590.

```bash
bash tianyi/platforms/MLU_590/lowpoly_world/run.sh \
    --prompt 'an isometric island with a lighthouse' --seed 42 --output /outputs/lowpoly_world/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 76 of 80 single-object images and 5 of 20 two-object images passed. The mean category accuracy was **0.60000** on MLU590 and **0.60625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model lowpoly_world
```
