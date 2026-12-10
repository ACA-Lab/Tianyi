# Wan2.2 T2V A14B Diffusers

Wan2.2 generates video from text with separate high-noise and low-noise denoisers. The MLU590 entry loads the pinned Diffusers checkpoint from Hugging Face and applies TorchAO INT8 weight-only quantization to both denoisers. It uses the publisher's 720p, 81-frame, 40-step settings with guidance 4.0 and 3.0. The VAE stays in FP32. [Publisher checkpoint and example](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/blob/5be7df9619b54f4e2667b2755bc6a756675b5cd7/README.md)

```sh
bash tianyi/platforms/MLU_590/wan22_t2v_a14b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_t2v_a14b/sample.mp4
```

The VBench evaluator generates 15 clips and scores the CLIP dimensions on the MLU590. The aligned retest averaged 0.696899 on MLU590 and 0.703141 on A100 over all 16 dimensions. [VBench T2V evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_t2v_a14b
```
