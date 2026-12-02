# AIdeaLab-VideoJP

The author’s sampler pairs its CogVideoX transformer with the LLM-jp 1.8B text encoder and the CogVideoX 2B VAE. At each of 25 Euler steps the transformer runs once on the prompt and once on an empty string, with guidance 2.5. The A100 run used the original English VBench prompts and produced 48 frames at 256 × 256 and 24 fps. [Publisher checkpoint](https://huggingface.co/aidealab/AIdeaLab-VideoJP/tree/3e102dbfb8c956f7c4bd5c8df1dfbcc02f3bc43f)

```sh
bash tianyi/models/aidealab_videojp/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/aidealab_videojp/sample.mp4
```

All 15 videos from `M000047-t2v-267` decoded successfully. The mean over the 16 VBench dimensions was **0.387223**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model aidealab_videojp
```
