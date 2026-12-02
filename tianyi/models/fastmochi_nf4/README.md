# FastMochi NF4

The distilled transformer loads in NF4 with BF16 computation. The remaining components use BF16, model CPU offload and VAE tiling. The evaluation used 8 steps, guidance 1.5 and 848 × 480 video at 24 fps. [Checkpoint](https://huggingface.co/FastVideo/FastMochi-diffusers/tree/92d7fc43102e9ba52d47d49fbab23e79a0d7fdfa)

```sh
bash tianyi/models/fastmochi_nf4/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fastmochi_nf4/sample.mp4
```

Run `M000646-t2v-11` produced 15 decodable videos of 163 frames each. Its mean over the 16 VBench dimensions was **0.597691**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model fastmochi_nf4
```
