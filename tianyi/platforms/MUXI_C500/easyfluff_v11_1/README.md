# EasyFluff V11.1

EasyFluff V11.1 is a Stable Diffusion checkpoint for illustrated characters. C500 and A100 use the same public checkpoint, with FP16 denoising and FP32 VAE decoding. Both generate 512 × 512 images with 50 DPM-Solver++ steps, v-prediction, guidance 7.5 and a CPU random generator. [Published weights](https://huggingface.co/zatochu/EasyFluff/tree/44fc3bd8c631119ea6f731e624009c62a7f1f99e)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the checkpoint and the Stable Diffusion 1.5 configuration from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/easyfluff_v11_1/run.sh \
  --prompt 'an illustrated fox in a green scarf' --seed 42 --output /outputs/easyfluff.png
```

Run the 100-prompt GenEval benchmark with the separate evaluation script. The archived scores were 0.68125 on C500 and 0.70625 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model easyfluff_v11_1
```
