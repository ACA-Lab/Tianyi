# CogVideoX-Fun 2B InP on Ascend 910B

[CogVideoX-Fun 2B](https://huggingface.co/alibaba-pai/CogVideoX-Fun-2b-InP) keeps the first frame and fills the next 48 at 672 × 384 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/cogvideox_fun_2b_inp/run.sh --image /workspace/tianyi/models/cogvideox_fun_2b_inp/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
```

The mean over 10 [VBench I2V](../../../../evaluation/vbench_i2v/) dimensions was **0.796478** on 15 image–prompt pairs.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model cogvideox_fun_2b_inp
```
