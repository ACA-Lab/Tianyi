# Yume-5B-720P

The A100 evaluation used the author image-to-video sampler in BF16 with four Euler steps and the original evaluation prompts. The short evaluation requests 33 frames at 832 × 480 and exports 29 frames at 16 fps. [Author implementation](https://github.com/stdstu12/YUME/tree/111c3fab7fb020d1e261a68be6ec78a3fecc8d5b) · [Pinned checkpoint](https://huggingface.co/stdstu123/Yume-5B-720P/tree/b117c778405246a0b932d7ec5873b01a4840da3a) · [Sampling arguments](config.json)

Example input · [input.jpg](input.jpg)

```bash
bash tianyi/models/yume_5b_720p/run.sh --image /workspace/tianyi/models/yume_5b_720p/input.jpg --prompt "A brown bear in the water with a fish in its mouth." --seed 42
python3 evaluation/vbench_i2v/evaluate.py --model yume_5b_720p
```

The archived 15-video VBench-I2V score is **0.8609522314346387**, the mean of ten dimensions.
