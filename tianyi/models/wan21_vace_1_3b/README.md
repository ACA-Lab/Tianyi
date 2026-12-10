# Wan2.1 VACE 1.3B Diffusers

The 1.3B run fixed the first frame to each VBench reference image and the last frame to the end of the [UniAnimate-DiT example video](https://raw.githubusercontent.com/ali-vilab/UniAnimate-DiT/61d882c25385042f0cf5bcdaf6853238d9756d68/data/videos/source_video.mp4). VACE fills the 79 masked frames between the two endpoints at 480 × 768. The GPU-resident BF16 pipeline, FP32 VAE and UniPC scheduler use 30 steps, guidance 5.0 and flow shift 3.0. [Publisher checkpoint](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers/tree/ec4d2cb062b548996b179d493fdd05340de702a1)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_vace_1_3b/run.sh --image /workspace/tianyi/models/wan21_vace_1_3b/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_vace_1_3b/sample.mp4
```

All 15 videos from `M002202-i2v-12` decoded at 16 fps on one A100. The mean across the 10 VBench dimensions was **0.724739**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_vace_1_3b
```
