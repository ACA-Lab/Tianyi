# PiD FLUX 2K on Ascend 910B

PiD upscales each image 4× in four steps. Give it a [JSONL manifest](../../../models/pid_flux_2k/sample-request.jsonl) with an image path and a prompt per line. Relative paths start at the manifest directory.

```bash
bash tianyi/platforms/Ascend_910B/pid_flux_2k/run.sh \
    --manifest /workspace/tianyi/models/pid_flux_2k/sample-request.jsonl --output-dir /outputs/restored
python3 -m evaluation.div2k_pid.evaluate_ascend910b --model pid_flux_2k
```

The first run downloads [PiD and the FLUX VAE](https://huggingface.co/nvidia/PiD) and [Gemma 2](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it). On the 100 [DIV2K validation pairs](../../../../evaluation/div2k_pid/), 910B scored 21.48696 dB PSNR and 0.55462 SSIM. A100 scored 21.48614 dB and 0.55457.
