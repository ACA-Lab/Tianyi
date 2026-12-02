# Shakker FLUX Vector Journey

Generate an image with the Vector Journey LoRA on FLUX.1-dev. One A100 holds the FP16 pipeline. The recorded generation used 1024 × 1024 pixels, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator. [Model](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Vector-Journey/tree/69d86c16cd87008cd1c4c15ba8a6307375672539) · [Sampling parameters](config.json)

```sh
bash tianyi/models/shakker_flux_vector_journey/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_vector_journey/bench.png
```

The archived GenEval run used 100 prompts. The detector accepted 79/80 single-object and 19/20 two-object images, yielding mean category accuracy **0.96875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_vector_journey
```
