# Arm Neural Super Sampling

Reconstruct an ordered sequence of rendered frames at 2× resolution using color, depth, motion, jitter and camera buffers. The archived run used the NSS v1 high-quality FP32 checkpoint with the PyTorch processing backend on one A100. [Arm model and license](https://huggingface.co/Arm/neural-super-sampling/tree/3dd6c4f054827a3d018330d5dfcd0b92e7d37974) · [Model Gym](https://github.com/arm/neural-graphics-model-gym/tree/cd738f23af990c53260e2b3aeb104bc091541e96)

```sh
bash tianyi/models/arm_nss/run.sh --test-dir inputs/nss/test --output-dir /outputs/predicted
```

```sh
python3 evaluation/arm_nss/evaluate.py
```

The evaluator downloads the official 100-frame NSS test sequence and uses the Model Gym metrics on unquantized predictions. The archived results were **26.35283 dB PSNR**, **0.89435363 SSIM**, and **24.43194 dB streaming tPSNR**. The underlying scene is Amazon Lumberyard Bistro, credited by Arm to Morgan McGuire's Computer Graphics Archive under CC BY 4.0. [Arm Neural Graphics Dataset and attribution](https://huggingface.co/datasets/Arm/neural-graphics-dataset)
