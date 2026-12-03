# Chroma2 Kaleidoscope

Generate an image on one A100 with the published `chroma2_kaleidoscope.safetensors` checkpoint. The archived ComfyUI run used 768 × 768 pixels, 20 Euler steps, guidance 3.5, the Flux2Scheduler schedule and the BF16 Qwen3-4B text encoder. [Checkpoint](https://huggingface.co/lodestones/Chroma2-Kaleidoscope/tree/7b2212134813e2a63dc8ccde06065992c9d706de) · [Workflow](workflow.json)

```sh
bash tianyi/models/chroma2_kaleidoscope/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/chroma2_kaleidoscope/bench.png
```

GenEval accepted 64/80 single-object and 9/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model chroma2_kaleidoscope
```
