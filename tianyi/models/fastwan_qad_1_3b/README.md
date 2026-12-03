# FastWan QAD 1.3B

Run the publisher’s FastWan QAD transformer in dense BF16 on one A100. The archived run used the full Wan snapshot, the UniPC flow scheduler with shift 3, three steps and guidance 1. FastVideo returns latents to the FP16 TAEHV decoder, which produces 81 frames at 832 × 480 and 16 fps. [FastWan checkpoint](https://huggingface.co/FastVideo/FastWan-QAD-1.3B/tree/621c6aeb900f9f9a2ebb9ea9ed74c0daf31d5e6a) · [TAEHV weights](https://huggingface.co/lightx2v/Autoencoders/blob/02cbfd1a0a336bbd87da49fd8cc155ed11ff123e/taew2_1.pth) · [Author inference script](https://github.com/hao-ai-lab/FastVideo/blob/e90be598e56138af5c82590f0d72f6fa2dfce400/examples/inference/optimizations/FastWan_QAD_TAEHV.py)

```sh
bash tianyi/models/fastwan_qad_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fastwan_qad_1_3b/swimming.mp4
```

Run `M000647-t2v-236` produced all 15 videos with seeds 42 through 56. Its unweighted mean across 16 VBench dimensions was **0.675721**. [VBench T2V protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model fastwan_qad_1_3b
```
