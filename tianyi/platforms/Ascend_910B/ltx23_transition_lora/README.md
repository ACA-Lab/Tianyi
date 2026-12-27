# LTX-2.3 Transition LoRA on Ascend 910B

The runner downloads [Joyfox’s adapter](https://huggingface.co/joyfox/LTX-2.3-Transition-LORA) and [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) and generates 25 frames at 576 × 320 and 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_transition_lora/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_transition_lora/sample.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) without adding a transition trigger.

```sh
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_transition_lora
```
