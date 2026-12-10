# Qwen-Image-Layered BF16

Decompose an input image into four RGBA layers on one A100. The archived run used the original BF16 weights, sequential CPU offload with the text encoder resident on the GPU, 50 steps, true CFG 4 and the 640 resolution bucket. Qwen's captioner supplies the English prompt. [Checkpoint](https://huggingface.co/Qwen/Qwen-Image-Layered/tree/8f0ca708dfff6ba1dd5f2d85d78f8c108a040bcf)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_image_layered/run.sh --image /workspace/tianyi/models/qwen_image_layered/castle.jpg --seed 42 \
    --output /outputs/layers
```

```sh
python3 evaluation/pie_layer_reconstruction/evaluate.py
```

The evaluation uses 100 original PIE-Bench images. It composites the four layers in their returned order over white and compares the result with the resized input in sRGB. Archived mean normalized RGB MAE was **0.02037254**, mean RMSE was **0.03180410**, and mean PSNR was **30.59942 dB**. The source bytes are verified against the frozen run. [PIE-Bench](https://github.com/cure-lab/PnPInversion) · [Image source](https://huggingface.co/datasets/UB-CVML-Group/PIE_Bench_pp/tree/734a53b065f9e7140489558c5d0633b241c58b24)
