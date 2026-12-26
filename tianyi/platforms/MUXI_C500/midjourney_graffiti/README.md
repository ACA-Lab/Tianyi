# Midjourney Graffiti

Midjourney Graffiti is a graffiti-style Stable Diffusion checkpoint. C500 and A100 use the same published weights, including the FP16 VAE, and generate 512 × 512 images with 50 PNDM steps, guidance 7.5 and a CPU random generator. [Published weights](https://huggingface.co/ShadoWxShinigamI/midjourney-graffiti/tree/88e4d3cfa8d8a6c55420bdb4bcf226535f99c5ec)

Use the shared C500 image with `MUXI_RENDER_DEVICE` set to your allocated render node. The launcher downloads the model from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/midjourney_graffiti/run.sh --prompt 'a bicycle mural on a brick wall' --seed 42 --output /outputs/example.png
```

Run all 100 GenEval prompts and score the images with the separate evaluator. The archived scores were 0.66250 on C500 and 0.64375 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midjourney_graffiti
```
