# RouWei 0.8

The A100 run used the Base FP16 checkpoint in ComfyUI. The workflow generated 1024 × 1024 images with 24 Euler ancestral steps, the normal schedule, and guidance 6. [Model](https://huggingface.co/Minthy/RouWei-0.8) · [Workflow](workflow.json)

```sh
bash tianyi/models/rouwei_08/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rouwei_08/bench.png
python3 evaluation/geneval/evaluate.py --model rouwei_08
```

GenEval accepted 71 of 80 single-object images and 14 of 20 two-object images. Mean category accuracy was **0.79375**. [GenEval protocol](../../../evaluation/geneval/README.md)
