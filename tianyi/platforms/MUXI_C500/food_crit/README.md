# Food Crit

Food Crit is a Stable Diffusion checkpoint for food photography. C500 and A100 use the same published weights, including the FP16 VAE, and generate 512 × 512 images with 50 PNDM steps, guidance 7.5 and a CPU random generator. [Published weights](https://huggingface.co/plasmo/food-crit/tree/b34f0967e3d296af6184a818b3c70d7aa2b4af50)

Use the shared C500 image with `MUXI_RENDER_DEVICE` set to your allocated render node. The launcher downloads the model from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/food_crit/run.sh --prompt 'a photograph of a plate of roasted peaches' --seed 42 --output /outputs/example.png
```

Run all 100 GenEval prompts and score the images with the separate evaluator. The archived scores were 0.60000 on C500 and 0.57500 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model food_crit
```
