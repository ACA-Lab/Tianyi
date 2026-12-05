# OpenVid STDiT

```sh
tianyi/models/openvid_stdit/run.sh --prompt "a person swimming in ocean" --output /outputs/openvid.mp4
python3 -m evaluation.vbench_t2v.evaluate --model openvid_stdit
```

STDiT-XL/2 generates 16 frames at 512 × 512 and 8 fps using 50 IDDPM steps and guidance 7. The archived A100 run kept the FP32 T5 encoder on CPU and ran the denoiser and VAE in BF16 on one A100. The 45 GB T5 checkpoint is cached alongside the other Hugging Face assets. [Author implementation](https://github.com/NJU-PCALab/OpenVid/tree/215fa7dc8adbc76cb183b4704c463b312181d3d1) · [Weights](https://huggingface.co/nkp37/OpenVid-1M/tree/93a4247a6f7c9e6b21b24f7b2950ac4c8fc33bda/model_weights)

Run `M001361-openvid-b1-t2v15-20261127` scored **0.7176713217372279** across 16 VBench dimensions on the frozen 15-prompt subset. [VBench protocol](../../../evaluation/vbench_t2v/README.md)
