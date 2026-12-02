# Illustrious v1.1.0 (calcuis)

Generate one image on an A100.

```sh
bash tianyi/models/illustrious_v110/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/illustrious_v110/bench.png
```

The run used `illustrious_v110.safetensors` and the native ComfyUI checkpoint loader. The Euler sampler ran 30 steps with the normal schedule, guidance 6 and denoise 1 at 768 × 768. [Published checkpoint](https://huggingface.co/calcuis/illustrious/tree/869ad890d195b199a875a3db8951705ae61cb69e) · [Workflow](workflow.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model illustrious_v110
```

The archived detector marked 68/80 single-object and 7/20 two-object images correct. The mean category accuracy is **0.6**. [GenEval protocol](../../../evaluation/geneval/README.md)
