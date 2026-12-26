# Jayn7 Z-Image-Turbo Q4_K_S on MLU590

This is Jayn7's Q4_K_S transformer for Z-Image-Turbo. The runtime dequantizes its linear weights to BF16 once, then runs inference on one MLU590 with model CPU offload. Inference uses 1024 × 1024 pixels, nine FlowMatch Euler steps, guidance 0 and an accelerator generator. [Hugging Face](https://huggingface.co/jayn7/Z-Image-Turbo-GGUF/tree/6e2dff8e3abd78051c1211fb5833a03818a2f3cc) · [Configuration](../../../models/jayn7_z_image_turbo_q4_k_s/config.json)

```sh
bash tianyi/platforms/MLU_590/jayn7_z_image_turbo_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/jayn7_z_image_turbo_q4_k_s/bench.png
```

Both platforms scored **0.950** on the shared 100-prompt GenEval set. The command generates images on MLU590 and scores them on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model jayn7_z_image_turbo_q4_k_s
```
