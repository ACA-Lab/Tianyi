# NoobAI XL V-Pred 1.0 on MLU590

This entry loads the published SDXL weights in FP16 and uses the archived GenEval settings of 512 × 512, 50 Euler steps with epsilon prediction, and guidance 7.5. The CPU generator uses the benchmark seeds. [Checkpoint](https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0/tree/66aa55e3469c27c29a89813cd35dd95fb7485fa1)

## Inference

```sh
tianyi/platforms/MLU_590/noobai_xl_vpred_1_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model noobai_xl_vpred_1_0
```

Both the archived MLU590 run and its A100 reference scored 0.00625 on 100 GenEval prompts.
