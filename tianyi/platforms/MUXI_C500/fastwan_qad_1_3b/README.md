# FastWan QAD 1.3B on MetaX C500

FastWan QAD 1.3B (M000647) generates short videos from text. The shared A100 and C500 pipeline uses dense BF16 inference, three UniPC steps with shift 3 and guidance 1, and the FP16 TAEHV decoder. It produces 81 frames at 832 × 480 and 16 fps. [FastWan checkpoint](https://huggingface.co/FastVideo/FastWan-QAD-1.3B/tree/621c6aeb900f9f9a2ebb9ea9ed74c0daf31d5e6a) · [TAEHV weights](https://huggingface.co/lightx2v/Autoencoders/blob/02cbfd1a0a336bbd87da49fd8cc155ed11ff123e/taew2_1.pth)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and run the inference launcher or the full VBench evaluation.

```sh
bash tianyi/platforms/MUXI_C500/fastwan_qad_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model fastwan_qad_1_3b
```

The 15-prompt run scored **0.677797** across the 16 VBench dimensions on C500. [Evaluation](../../../../evaluation/vbench_t2v)
