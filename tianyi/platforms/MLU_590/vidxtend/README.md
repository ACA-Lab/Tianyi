# VidXTend on MLU590

VidXTend continues eight RGB context frames with eight predicted frames. It uses the FP16 checkpoint and OpenCLIP image conditioning, with 50 DDIM steps, guidance 7.5 and eta 1. The shared MLU590 image uses native xFormers and model CPU offload. [Weights](https://huggingface.co/benjamin-paine/vidxtend/tree/f571250b56dac7f16606c28eb3735933f746dd52)

```sh
tianyi/platforms/MLU_590/vidxtend/run.sh --frames /outputs/context/{001,002,003,004,005,006,007,008}.png \
  --prompt 'a cook prepares food items in a metal bowl' --seed 42 --output-dir /outputs/continuation
```

```sh
python3 evaluation/msrvtt_vidxtend/evaluate_MLU590.py --model vidxtend
```

The evaluation downloads the same 15 clips, extracts 16 frames at 8 fps and compares the eight predicted frames with the recorded continuation using PSNR and SSIM. [MSR-VTT evaluation](../../../../evaluation/msrvtt_vidxtend/README.md)
