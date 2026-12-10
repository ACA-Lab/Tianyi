# Wan2.2 T2V A14B Diffusers

The A100 run applied TorchAO INT8 weight-only quantization in groups of 128 to both denoisers. The VAE stayed in FP32. The high-noise and low-noise denoisers use guidance 4.0 and 3.0 for the 40-step UniPC schedule at 1280 × 720, with model CPU offload and a seeded CPU generator. [Publisher checkpoint](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)

```sh
bash tianyi/models/wan22_t2v_a14b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_t2v_a14b/sample.mp4
```

All 15 videos in the aligned retest decoded at 16 fps on one A100. The mean over the 16 VBench dimensions was **0.703141**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan22_t2v_a14b
```
