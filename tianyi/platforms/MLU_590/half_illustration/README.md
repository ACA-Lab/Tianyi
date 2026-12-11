# Half Illustration on MLU590

[Half Illustration](https://huggingface.co/davisbro/half_illustration/tree/34294fde98023082a2fe973ec2232ae776be85dd) is an illustration LoRA for FLUX.1-dev. The launcher downloads the original adapter from Hugging Face and the base model from ModelScope. It uses BF16 and model CPU offload to run the pipeline on one MLU590.

## Inference

```sh
bash tianyi/platforms/MLU_590/half_illustration/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both platforms use 512 × 512 output, 20 FlowMatch Euler steps, guidance 3.5 and a T5 sequence length of 256.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model half_illustration
```

The archived GenEval scores over 100 prompts were 0.90000 on MLU590 and 0.88125 on A100.
