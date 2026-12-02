# Wan2.1 T2V 1.3B Diffusers

Qwen2.5-14B-Instruct first expands each English prompt with the author’s English system message and the request seed. Wan uses the same seed in a separate CPU generator. The FP32 VAE decodes 81 frames at 832 × 480 after 50 UniPC steps with guidance 5.0. The system message is from the [Wan2.1 prompt expander](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/utils/prompt_extend.py), copyright 2024–2025 The Alibaba Wan Team Authors, Apache-2.0. [Publisher checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)

```sh
bash tianyi/models/wan21_t2v_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_t2v_1_3b/sample.mp4
```

All 15 videos from `M002198-t2v-06` decoded at 15 fps on one A100. The mean over the 16 VBench dimensions was **0.766279**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_t2v_1_3b
```
