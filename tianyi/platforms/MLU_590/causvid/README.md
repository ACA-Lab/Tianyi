# CausVid on MLU590

CausVid generates video autoregressively with Wan 2.1 1.3B components. The launcher downloads the pinned [CausVid checkpoint](https://huggingface.co/tianweiy/CausVid/tree/b545eb2728fc9d1515023a270b847f7b24b3aa89) and [Wan weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a). The author sampler uses three BF16 denoising steps and writes 81 frames at 832 × 480 and 16 fps. MLU performs the FP64 rotary embedding and flow conversion on CPU.

```sh
tianyi/platforms/MLU_590/causvid/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/causvid.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model causvid
```

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips over 16 dimensions. The archived means are 0.653197 on A100 and 0.684797 on MLU590.
