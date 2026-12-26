# PiD FLUX 2K on MetaX C500

PiD enlarges a low-resolution image by 4× using a caption and the FLUX VAE encoding. The C500 and A100 runners use the same BF16 decoder, four sampling steps, CFG 1 and zero latent degradation. [Decoder and VAE](https://huggingface.co/nvidia/PiD/tree/1b9b0872cef786e527ecc5f12b5ab2e6a02d55a4/checkpoints) · [Gemma caption encoder](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it/tree/569d9809d0c8b6722d4d31b5a77a2ec7a400650a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned render node. Each line names an image relative to the manifest and gives its caption.

Example inputs · [sample-request.jsonl](../../../models/pid_flux_2k/sample-request.jsonl) · [bench-low-res.jpg](../../../models/pid_flux_2k/bench-low-res.jpg)

```sh
bash tianyi/platforms/MUXI_C500/pid_flux_2k/run.sh \
  --manifest /workspace/tianyi/models/pid_flux_2k/sample-request.jsonl \
  --output-dir /outputs/restored
```

The 100-image DIV2K validation run scored **21.47733 dB** RGB PSNR and **0.55388** SSIM on C500. [Evaluation protocol](../../../../evaluation/div2k_pid/README.md)

```sh
python3 -m evaluation.div2k_pid.evaluate_MUXIC500
```
