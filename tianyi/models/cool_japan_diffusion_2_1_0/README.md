# Cool Japan Diffusion 2.1.0

Generate a single image on an A100.

```sh
bash tianyi/models/cool_japan_diffusion_2_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cool_japan_diffusion_2_1_0/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7 and a CUDA generator for 512 × 512 images. The negative prompt in the configuration is applied to every input. [Published model](https://huggingface.co/aipicasso/cool-japan-diffusion-2-1-0/tree/7701952711bdd0823c159f04bf6ee8a147532442) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model cool_japan_diffusion_2_1_0
```

The archived results give 60/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.45**. [GenEval protocol](../../../evaluation/geneval/README.md)
