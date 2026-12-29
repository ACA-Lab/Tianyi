# CogVideoX-Fun V1.5 HPS2.1 on Ascend 910B

The [HPS2.1 LoRA](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-Reward-LoRAs) runs at strength 0.7 with [CogVideoX-Fun V1.5 5B](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP). Each clip has 85 frames at 512 × 512 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/cogvideox_fun_v15_hps21/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.650796** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model cogvideox_fun_v15_hps21
```
