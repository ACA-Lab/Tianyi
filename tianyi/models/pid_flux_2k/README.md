# PiD FLUX 2K

The four-step PiD pixel decoder enlarges a low-resolution image by 4×, conditioned on a caption and the FLUX VAE encoding. The A100 run used BF16, CFG 1 and zero latent degradation. [Author source](https://github.com/nv-tlabs/PiD/tree/2c8814c2b91cc41a2be7809962c891e0d0ccff5f) · [Decoder and VAE](https://huggingface.co/nvidia/PiD/tree/1b9b0872cef786e527ecc5f12b5ab2e6a02d55a4/checkpoints) · [Gemma caption encoder](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it/tree/569d9809d0c8b6722d4d31b5a77a2ec7a400650a)

Supply a JSONL manifest with one image and caption per line. Image paths are relative to the manifest or absolute inside the container.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [bench-low-res.jpg](bench-low-res.jpg)

```json
{"image": "bench-low-res.jpg", "prompt": "A photograph of a wooden bench."}
```

```sh
bash tianyi/models/pid_flux_2k/run.sh --manifest /workspace/tianyi/models/pid_flux_2k/sample-request.jsonl --output-dir /outputs/restored
python3 evaluation/div2k_pid/evaluate.py --model pid_flux_2k
```

The 100-image DIV2K validation run produced mean RGB PSNR **21.486142377625857 dB** and SSIM **0.5545735009319288**. [Evaluation](../../../evaluation/div2k_pid/README.md)
