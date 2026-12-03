# URSA-1.7B-FSQ320

URSA generates a clip from a prompt prefixed with `motion=9.0,`. The checkpoint contains its own transformer, Cosmos FSQ autoencoder, Qwen tokenizer and kinetic scheduler. [Model release](https://huggingface.co/BAAI/URSA-1.7B-FSQ320/tree/2e144d3898adc01b1767030108fedacf571ee52b) · [URSA code](https://github.com/baaivision/URSA/tree/68ed282b0ed788cf02d0cc615ef2a8b96c855dba)

```sh
bash tianyi/models/ursa_17b_fsq320/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ursa_17b_fsq320/sample.mp4
```

Run `M000191-t2v-26` evaluated 15 frozen prompts with seeds 42–56 on one A100. Each clip contained 49 frames at 512 × 320 and 12 fps. Sampling used FP16, 50 steps and guidance 7. All videos decoded. The mean over the 16 VBench dimensions was **0.74638**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ursa_17b_fsq320
```
