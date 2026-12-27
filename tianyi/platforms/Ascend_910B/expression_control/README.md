# ExpressionControl on Ascend 910B

Generate a 768 × 768 image with [Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) and the [happy expression LoRA](https://huggingface.co/NO8D/ExpressionControl). Accept the base model license on Hugging Face before the first run.

```sh
bash tianyi/platforms/Ascend_910B/expression_control/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/expression_control.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model expression_control
```
