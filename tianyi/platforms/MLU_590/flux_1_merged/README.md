# FLUX.1 Merged on MLU590

FLUX.1 Merged is a text-to-image checkpoint from sayakpaul. The GenEval configuration uses 1184 × 880 images, four FlowMatch Euler steps, and guidance 3.5. The MLU port keeps the original FP64 rotary table calculation on CPU and runs BF16 model inference on the card. [Hugging Face](https://huggingface.co/sayakpaul/FLUX.1-merged/tree/a561fd697deb88e5538ebd19e176d726012333cf) · [Configuration](../../../models/flux_1_merged/config.json)

```sh
bash tianyi/platforms/MLU_590/flux_1_merged/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_1_merged/bench.png
```

The 100-prompt GenEval retest scored **0.93125** on MLU590 with TF32 matmul disabled. The A100 run scored **0.950**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_1_merged
```
