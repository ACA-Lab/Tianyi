# FlashVSR Tiny on MetaX C500

FlashVSR Tiny restores and upscales videos by 4× in a single diffusion step. C500 uses the same BF16 checkpoint, seed, guidance scale 1 and block mask as A100. It runs the masked attention with PyTorch SDPA. [Model weights](https://huggingface.co/JunhaoZhuang/FlashVSR/tree/e66dcfc0e155367370871f6e59fd0805b16093e1)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to your allocated render node and put the source video in the host's `outputs` directory. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flashvsr_tiny/run.sh --input /outputs/input.mp4 --output /outputs/flashvsr.mp4 --seed 42
python3 evaluation/reds_flashvsr/evaluate_MUXIC500.py --model flashvsr_tiny
```

Evaluation downloads the 100 paired frames from REDS validation sequence 027, restores three overlapping windows and scores the decoded MP4 frames. The recorded mean RGB PSNR was **19.8506 dB** on C500 and **19.8384 dB** on A100. [Evaluation](../../../../evaluation/reds_flashvsr)
