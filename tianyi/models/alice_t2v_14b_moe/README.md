# Alice T2V 14B MoE

Alice supplies separate high- and low-noise experts for Wan2.2. Each expert has six shards. The launcher reads them into the state dictionary consumed by Diffusers’ original-checkpoint converter. The official Wan2.2 T2V base provides the text encoder, tokenizer, VAE and scheduler. The run uses FP8 expert storage, BF16 compute and CPU offload. [Alice weights](https://huggingface.co/gomirageai/Alice-T2V-14B-MoE/tree/29c581831c6adeaece43f9961bd60e9c191c5db1) · [Wan2.2 base](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)

```sh
bash tianyi/models/alice_t2v_14b_moe/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/alice/video.mp4
```

Run `M000730-b1-vbench15-20261114` split 15 prompts across three independent A100 workers. Each generated video has 81 frames at 832 × 480 and 16 fps, using 30 inference steps and CFG 5. All 15 decoded successfully. The mean of the 16 VBench dimensions was **0.715882**, using one of five samples per prompt. [Frozen prompts and evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model alice_t2v_14b_moe
```
