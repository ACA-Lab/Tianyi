# Cinemo

Cinemo animates a reference image using a motion bucket of 8 and a temporal VAE. The source image conditions the latents through a low-pass DCT filter. The sampler generates 15 frames in 50 DDIM steps with guidance 7.5 and prepends the reconstructed reference frame. [Model weights](https://huggingface.co/maxin-cn/Cinemo/tree/88d88711a69f83e6e53a06e522fc3d151103803f) · [Author sampler](https://github.com/maxin-cn/Cinemo/tree/7cd7f2733025d5bc81320f4b596adfd6dc81268f)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/cinemo/run.sh --image /workspace/tianyi/models/cinemo/bear.jpg --prompt 'A bear fishing in a stream' --seed 42 --output /outputs/cinemo/sample.mp4
```

Run `M001243-i2v-02` used one A100 and CPU DCT mixing. All 15 clips decoded at 512 × 320, 16 frames and 8 fps. The 10-dimension VBench-I2V mean was **0.811726**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model cinemo
```
