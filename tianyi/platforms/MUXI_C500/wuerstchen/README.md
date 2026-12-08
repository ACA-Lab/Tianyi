# Würstchen on MetaX C500

Würstchen generates a compact image representation with a diffusion prior,
then turns it into a 512 × 512 image with a diffusion decoder and Paella
VQGAN. Both platforms load the same FP16 components. The prior uses 60 steps
and guidance 4, and the decoder uses 50 steps and guidance 7.5. Both stages
consume the same seeded CPU generator.
[Prior weights](https://huggingface.co/warp-ai/wuerstchen-prior) ·
[Decoder weights](https://huggingface.co/warp-ai/wuerstchen)

Run inference from the repository root with the shared MUXI C500 image.
The first run downloads both checkpoints.

```sh
bash tianyi/platforms/MUXI_C500/wuerstchen/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. The mean
category accuracy was 0.56250 on A100 and 0.56875 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wuerstchen
```
