# LTX-2.3 Transition LoRA

The native single-stage graph applies the distilled adapter at 0.5 and the transition adapter at 1.0, with eight Euler ancestral CFG++ steps, manual sigmas and CFG 4. The test uses the frozen prompts verbatim, without the author’s transition trigger. [Publisher weights](https://huggingface.co/joyfox/LTX-2.3-Transition-LORA/tree/685118b10fdc2aea63b47bbc6c395fe8c602db53) · [Workflow](workflow.json)

```sh
bash tianyi/models/ltx23_transition_lora/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_transition_lora/sample.mp4
```

Run `M000965-vbench15-20261124` scored 15 videos at 576 × 320 with 25 frames at 24 fps. Its text-to-video proxy score averaged **0.660335** across the 16 VBench dimensions. [Frozen inputs and scoring](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_transition_lora
```
