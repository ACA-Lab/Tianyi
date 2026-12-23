# Proteus v0.1

Proteus v0.1 is an SDXL text-to-image model. Run the following command from the repository root to generate an image on an A100.

```sh
bash tianyi/models/proteus_v0_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_v0_1/bench.png
```

The first run downloads the Diffusers components from Hugging Face, including the bundled VAE. The GenEval configuration uses FP16, 1024 × 1024 pixels, 20 KDPM2 Ancestral steps, guidance 7, a fixed negative prompt and a CUDA generator. [Published model](https://huggingface.co/dataautogpt3/ProteusV0.1/tree/df03cdcf9710582988b9ceb2bde3059a3f5401a9) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model proteus_v0_1
```

The archived results give 80/80 correct single-object prompts and 16/20 correct two-object prompts. The mean of the two category accuracies is **0.9**. [GenEval protocol](../../../evaluation/geneval/README.md)
