# Nunchaku Qwen-Image INT4 on Ascend 910B

The runner downloads the [INT4 R32 transformer](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image) and the [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) text encoder and VAE.

```bash
bash tianyi/platforms/Ascend_910B/nunchaku_qwen_image/run.sh --prompt 'a photo of a bench' --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nunchaku_qwen_image
```
