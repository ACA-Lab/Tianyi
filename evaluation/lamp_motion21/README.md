# LAMP Motion21

The fixture contains 21 authored prompts across seven camera translations. A prompt passes when all four segments match the requested translation and declare zero rotation. The A100 archive recorded 20 correct prompts out of 21, for **0.9523809524**. This metric covers the planner's text tags.

```sh
bash scripts/run_a100.sh a100-cu124-lamp python -m evaluation.lamp_motion21.evaluate
```
