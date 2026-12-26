# PhyMotion Causal Forcing 1.3B on MLU590

PhyMotion is a LoRA for Causal Forcing, the autoregressive variant of Wan 2.1 T2V 1.3B. The runner loads the pinned Wan and Causal Forcing weights and merges the LoRA in BF16. It follows the author's four-step, CFG 3 preset and generates 45 frames at 832 × 480 and 16 fps. [Model and author's preset](https://huggingface.co/6kplus/PhyMotion-CausalForcing-1.3B)

## Inference

```sh
bash tianyi/platforms/MLU_590/phymotion_causal_forcing/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/phymotion.mp4
```

## Evaluation

The VBench runner generates 15 clips on MLU590 and scores the 16 dimensions on the CPU.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model phymotion_causal_forcing
```
