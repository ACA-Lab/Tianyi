# CausVid

Tianwei Yin et al.'s CausVid uses a three-step autoregressive sampler with Wan 2.1 1.3B components. The archived run used one A100 and generated 81 frames at 832 × 480 and 16 fps in BF16. The launcher downloads the pinned weights from Hugging Face. [Author source and CC BY-NC-SA 4.0 license](https://github.com/tianweiy/CausVid/tree/adb6a5ecd07666b4d0290042915c8406e6d5ce22) · [CausVid checkpoint](https://huggingface.co/tianweiy/CausVid/tree/b545eb2728fc9d1515023a270b847f7b24b3aa89) · [Wan 2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

```bash
bash tianyi/models/causvid/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/causvid.mp4
python3 evaluation/vbench_t2v/evaluate.py --model causvid
```

The archived 15-video VBench score is **0.653197**, the mean of 16 dimensions.
