# Neta Lumina v1.0

Load the all-in-one BF16 checkpoint with ComfyUI’s checkpoint loader. The graph adds the author’s anime instruction prefix to each prompt, uses the frozen negative prompt and samples with `res_multistep`, `linear_quadratic` scheduling and shift 6. The A100 run used 1024 × 1024, 40 steps and CFG 5. [Checkpoint](https://huggingface.co/neta-art/Neta-Lumina/tree/65c078e75781946e9f3423fe41457adae3eba3cd) · [Workflow](workflow.json)

```sh
bash tianyi/models/neta_lumina_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/neta_lumina_v1/bench.png
```

GenEval accepted 69/80 single-object images and 11/20 two-object images. Mean category accuracy was **0.70625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model neta_lumina_v1
```
