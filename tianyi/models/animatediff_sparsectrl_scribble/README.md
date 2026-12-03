# AnimateDiff SparseCtrl Scribble

M000784 generates a 16-frame animation from a caption and three white-on-black outlines. It pairs the SparseCtrl scribble control network with Realistic Vision 5.1, the v3 motion adapter and motion LoRA. The one-A100 run used 25 DEIS steps, CFG 7.5 and 8 fps at 512 × 288. [Publisher’s model](https://huggingface.co/guoyww/animatediff-sparsectrl-scribble) · [Sampling settings](config.json)

```sh
bash tianyi/models/animatediff_sparsectrl_scribble/run.sh --scribbles /outputs/first.png /outputs/middle.png /outputs/last.png --prompt "A cyclist rides along a mountain trail." --output /outputs/cyclist.mp4
python3 evaluation/davis_scribble/evaluate.py --model animatediff_sparsectrl_scribble
```

Mean paired-video PSNR was **10.345681 dB** across 15 DAVIS validation sequences. [Evaluation](../../../evaluation/davis_scribble)
