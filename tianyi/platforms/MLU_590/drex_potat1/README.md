# DREX Potat1 on MLU590

[DREX Potat1](https://huggingface.co/DREX-Institute/potat1.pth) replaces the denoiser in [DAMO text-to-video](https://huggingface.co/ali-vilab/modelscope-damo-text-to-video-synthesis). The launcher downloads the DREX checkpoint and DAMO's OpenCLIP and VQGAN weights. Both platforms use ModelScope 1.4.2 with 50 DDIM steps and guidance 9 to generate 16 frames at 256 × 256 and 8 fps.

## Inference

```sh
bash tianyi/platforms/MLU_590/drex_potat1/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/drex_potat1/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/) generates 15 clips on the MLU590 and scores them on CPU. The mean across 16 dimensions was 0.64980 on MLU590 and 0.62255 on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model drex_potat1
```
