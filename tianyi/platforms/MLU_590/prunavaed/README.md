# PrunaVAED on MLU590

[PrunaVAED](https://huggingface.co/PrunaAI/PrunaVAED/tree/4baacd7ef66a6131439542c1f05872afe042e128) uses a pruned LTX-2.3 decoder. It reconstructs nine 448 × 256 frames in BF16 from the encoder posterior mode, with VAE tiling disabled on both platforms.

```sh
bash tianyi/platforms/MLU_590/prunavaed/run.sh --input /outputs/input.mp4 --output /outputs/reconstructed.mp4
```

```sh
python3 evaluation/davis_video_vae/evaluate_MLU590.py --model prunavaed
```

The benchmark computes RGB PSNR over 15 DAVIS 2017 validation clips before video encoding. [Dataset and scoring](../../../../evaluation/davis_video_vae/README.md)
