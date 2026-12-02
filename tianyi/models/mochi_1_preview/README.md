# Mochi 1 Preview

The FP32 release runs with sequential CPU offload, tiled VAE decoding and BF16 autocast during sampling. Each 84-frame request decoded to 79 frames. The evaluation used 64 steps, guidance 4.5 and 848 × 480 video at 30 fps. [Checkpoint](https://huggingface.co/genmo/mochi-1-preview/tree/14be5fcea23095ed330cb214647916a451e38b6e)

```sh
bash tianyi/models/mochi_1_preview/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/mochi_1_preview/sample.mp4
```

Run `M000712-t2v-07` produced 15 decodable videos of 79 frames each. Its mean over the 16 VBench dimensions was **0.68379**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model mochi_1_preview
```
