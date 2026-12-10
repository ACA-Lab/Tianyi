# I2VGen-XL

Generate 16 frames at 448 × 256 and 8 fps on one A100. Each RGB condition image is resized to 448 × 256 with bicubic sampling. The FP16 I2VGen-XL pipeline uses model CPU offload, a CPU generator and 20 DDIM steps with guidance 7.5. [Model release](https://huggingface.co/ali-vilab/i2vgen-xl/tree/39e1979ea27be737b0278c06755e321f2b4360d5)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/i2vgen_xl/run.sh --image /workspace/tianyi/models/i2vgen_xl/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/i2vgen_xl/sample.mp4
```

All 15 videos from `M000072-i2v-44` decoded successfully. The mean across the 10 VBench dimensions was **0.754091**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model i2vgen_xl
```
