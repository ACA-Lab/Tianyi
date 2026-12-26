# IC-Custom

The position-free route takes a reference image and an instruction. The author prepares the blank target and mask at the reference aspect ratio. The archived run used one A100, BF16 denoising, 30 steps, guidance 40, true CFG 3 and FlashAttention. It offloads the model and runs the FP32 decoder on CPU in row tiles to preserve the full output dimensions.

Example input · [mug.png](mug.png)

```bash
bash tianyi/models/ic_custom/run.sh --image /workspace/tianyi/models/ic_custom/mug.png \
    --prompt "Place the object on a wooden table in a sunny room." \
    --output /outputs/custom.png
python3 evaluation/imgedit/evaluate.py --model ic_custom
```

The VAE draws noise twice per edit. Both platforms start that stream at seed 342463755988717 and process the 50 requests in dataset order. Downloading FLUX.1 Fill and Redux requires Hugging Face access. [Author code and license](https://github.com/TencentARC/IC-Custom/tree/660fd76463651420633c822ac117df0c9d55a31a) · [IC-Custom weights](https://huggingface.co/TencentARC/IC-Custom/tree/bdf818a39c045bfedacf8d12d97d99a291860ee8)
