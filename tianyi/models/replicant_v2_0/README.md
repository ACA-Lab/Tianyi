# Replicant v2.0

[Replicant v2.0](https://huggingface.co/gsdf/Replicant-V2.0/tree/b307098c41be34b3bc027b3c867b85da8b76c10a) generates illustrations and photos from text. The first run downloads the checkpoint and [SD 2.1 configuration](<https://modelscope.cn/models/Manojb/stable-diffusion-2-1-base/files?Revision=0e9833715ef10296540586b6aaa0e399c2e008cb>). The text encoder runs in FP16 on CPU. The A100 denoises in FP16 and decodes with the FP32 VAE.

## Inference

```sh
bash tianyi/models/replicant_v2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/replicant_v2_0.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/) uses the first pass of the author's portrait example at 640 × 960 with 25 DPM++ 2M Karras steps, guidance 10 and CPU seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model replicant_v2_0
```
