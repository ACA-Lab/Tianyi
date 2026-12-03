# Wan2.2 TI2V-5B Native

Use the publisher’s WanTI2V implementation for text-to-video generation on one A100. It loads the original three transformer shards, Wan2.2 VAE and UMT5 encoder. The encoder stays on CPU and the native loader casts the transformer to BF16. [Native checkpoint](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e) · [Publisher’s inference code](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff)

The A100 run generated 121 frames at 1280 × 704 and 24 fps, using native UniPC with 50 steps, shift 5, guidance 5 and CPU offload. [Inference settings](config.json)

```sh
bash tianyi/models/wan22_ti2v_5b_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_ti2v_5b_native/swimming.mp4
```

All 15 archived videos decoded successfully. The mean over the 16 VBench dimensions was **0.694643**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan22_ti2v_5b_native
```
