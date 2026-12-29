# CausVid on Ascend 910B

The runner downloads [CausVid](https://huggingface.co/tianweiy/CausVid/tree/b545eb2728fc9d1515023a270b847f7b24b3aa89) and [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) from Hugging Face. Each clip has 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/causvid/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/causvid.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model causvid
```

For noncommercial use. See [Tianwei Yin et al.’s code and license](https://github.com/tianweiy/CausVid/tree/adb6a5ecd07666b4d0290042915c8406e6d5ce22) and the checkpoint license above.
