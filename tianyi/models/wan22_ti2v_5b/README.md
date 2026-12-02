# Wan2.2 TI2V 5B Diffusers

The archived text-to-video run used the BF16 Wan pipeline with a separate FP32 VAE and model CPU offload. Diffusers retained the transformer’s normalization and time-embedding parameters in FP32. The output resolution was 1280 × 704. On one A100, sampling takes 50 UniPC steps with guidance 5.0 and a CPU generator to produce 121 frames at 24 fps. [Publisher checkpoint](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635)

```sh
bash tianyi/models/wan22_ti2v_5b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_ti2v_5b/sample.mp4
```

All 15 videos from `M002212-t2v-05` decoded successfully. The mean across the 16 VBench dimensions was **0.620395**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan22_ti2v_5b
```
