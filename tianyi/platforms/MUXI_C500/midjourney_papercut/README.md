# MidJourney PaperCut

MidJourney PaperCut is a Stable Diffusion checkpoint for cut-paper illustrations. C500 and A100 use the same published weights, including the FP16 VAE, and generate 512 × 512 images with 50 PNDM steps, guidance 7.5 and a CPU random generator. [Published weights](https://huggingface.co/ShadoWxShinigamI/MidJourney-PaperCut/tree/1cd36e9ffccedf8be2746e2f41d8fc7531280a7d)

Use the shared C500 image with `MUXI_RENDER_DEVICE` set to your allocated render node. The launcher downloads the model from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/midjourney_papercut/run.sh --prompt 'a layered paper cutout of a fox in a forest' --seed 42 --output /outputs/example.png
```

Run all 100 GenEval prompts and score the images with the separate evaluator. The archived scores were 0.48125 on C500 and 0.50000 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midjourney_papercut
```
