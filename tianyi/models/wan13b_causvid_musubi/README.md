# Wan 1.3B CausVid Musubi

The adapter adds low-rank updates, bias differences and normalization weights to the Wan 1.3B transformer. The A100 run merged all 1,405 tensors at scale 1 and offloaded the BF16 pipeline between stages. Four sampling steps at guidance 1 produce 17 frames at 256 × 256 and 15 fps. [Adapter](https://huggingface.co/AlekseyCalvin/Wan1.3B_CausVid_LoRA_MisubiDiffusers_Conversion/tree/76ce4e1749c9c732fe035e3df8dcda7f5d853fe3) · [Base](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)

```sh
bash tianyi/models/wan13b_causvid_musubi/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan13b_causvid_musubi/sample.mp4
```

All 15 videos from `M000071-t2v-20` decoded successfully. The mean over the 16 VBench dimensions was **0.441623**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan13b_causvid_musubi
```
