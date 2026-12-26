# iMontage

iMontage generates an image from a text prompt. The text-to-image workflow
takes an empty reference list and returns one 768 × 768 frame. It uses the
BF16 denoiser for 50 Euler steps at guidance 6, with an FP16 VAE and text
encoders. The launcher downloads the iMontage checkpoint and the pinned
FastHunyuan components on first use.
[Author code](https://github.com/Kr1sJFU/iMontage/tree/ea5cff4b1525cac9fc046e12be7d35693dca388a) ·
[Checkpoint](https://huggingface.co/Kr1sJ/iMontage/tree/ce35ca99cea019e6efea7aa27810cef3ffaa7704)

```sh
bash tianyi/platforms/MLU_590/imontage/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

GenEval uses the same balanced 100-prompt subset and seed sequence as
the A100 run. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model imontage
```
