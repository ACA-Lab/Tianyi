# Nitro-E 512 on Ascend 910B

The runner downloads [Nitro-E](https://huggingface.co/amd/Nitro-E), [Llama 3.2 1B](https://modelscope.cn/models/LLM-Research/Llama-3.2-1B) and [DC-AE](https://modelscope.cn/models/mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers).

```bash
bash tianyi/platforms/Ascend_910B/nitro_e/run.sh --prompt "A sailboat at sunset" --output /outputs/image.png
```

Evaluate the first 100 [GenEval](../../../../evaluation/geneval/) prompts.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nitro_e
```
