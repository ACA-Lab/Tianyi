# 10Eros v1.4 INT8 ConvRot

The workflow applies the 10Eros ConvRot diffusion weights to LTX-2.3. The input image conditions the first frame at strength 0.7. The Euler ancestral CFG++ sampler runs 30 steps with guidance 4 and decodes both video and audio. [10Eros checkpoint](https://huggingface.co/CornLogic/10EROS_1.4_Int8_ConvRot/tree/58411c00a3a589ed49434d871f2078b0dd9e9ac3) · [INT8 Fast loader](https://github.com/BobJohnson24/ComfyUI-INT8-Fast/tree/48a88b2fde88e986c6444fa1f51589b6089d04f3)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_10eros_int8_convrot/run.sh --image /workspace/tianyi/models/ltx23_10eros_int8_convrot/bear.jpg --prompt 'A bear fishing in a stream' --seed 42 --output /outputs/ltx23_10eros_int8_convrot/sample.mp4
```

Run `M000415-vbench-i2v-15-20261130` split the 15 VBench-I2V image–prompt pairs across two A100s, one GPU per clip. Each clip has 65 frames at 576 × 576 and 24 fps. All 15 decoded. The mean of the 10 dimension scores was **0.7959513749510795**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_10eros_int8_convrot
```
