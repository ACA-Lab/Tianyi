# PrunaVAED

The publisher’s pruned LTX-2.3 decoder reconstructs nine 448 × 256 frames from the encoder posterior mode. Inference uses BF16 without VAE tiling. The single-A100 DAVIS run scored **22.927986 dB** mean RGB reconstruction PSNR over 15 clips. [Model weights and decoder patch](https://huggingface.co/PrunaAI/PrunaVAED/tree/4baacd7ef66a6131439542c1f05872afe042e128) · [Evaluation](../../../evaluation/davis_video_vae/README.md)

Example input · [road-motion.mp4](road-motion.mp4)

```sh
bash tianyi/models/prunavaed/run.sh --input /workspace/tianyi/models/prunavaed/road-motion.mp4 --output /outputs/reconstructed.mp4
python3 evaluation/davis_video_vae/evaluate.py --model prunavaed
```
