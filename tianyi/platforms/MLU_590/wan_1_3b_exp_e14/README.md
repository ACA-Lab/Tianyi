# Wan 1.3B epoch 14 on MLU590

This port uses the experiment’s epoch-14 transformer with the BF16 Wan2.1 1.3B pipeline. One MLU590 holds the full model. The shared configuration produces 17 frames at 832 × 480 and 8 FPS, with 16 steps, guidance 4.5 and a CPU seed generator. The pipeline and transformer download from Hugging Face. [Transformer](https://huggingface.co/NSFW-API/NSFW_Wan_1.3b/tree/4d8db25317335b4a0cfbefad9877b893f08dbc67) · [Sampling settings](../../../models/wan_1_3b_exp_e14/config.json)

```sh
bash tianyi/platforms/MLU_590/wan_1_3b_exp_e14/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan_1_3b_exp_e14/swimmer.mp4
```

VBench generates 15 videos and evaluates the same 16 dimensions as A100. The archived mean was **0.684170** on MLU590 and **0.672002** on A100. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan_1_3b_exp_e14
```
