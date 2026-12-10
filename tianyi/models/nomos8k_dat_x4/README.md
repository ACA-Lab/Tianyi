# 4xNomos8kDAT

The PyTorch model uses the author’s dual aggregation transformer and the Nomos8k photo checkpoint. Phips publishes the 4× restoration weights under CC BY 4.0. [Checkpoint and model card](https://huggingface.co/Phips/4xNomos8kDAT/tree/b727ff61e956d7c170b0a00f6c5f86efb75ea190)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/nomos8k_dat_x4/run.sh --image /workspace/tianyi/models/nomos8k_dat_x4/bench-128.png --output /outputs/upscaled.png
python3 evaluation/div2k_dat/evaluate.py --model nomos8k_dat_x4
```

One A100 reconstructed 100 DIV2K validation crops from 64 × 64 bicubic inputs. The original run recorded mean RGB PSNR **25.033679 dB**, mean SSIM **0.685763** and paired KID **0.0028552343**. [Evaluation](../../../evaluation/div2k_dat/README.md)
