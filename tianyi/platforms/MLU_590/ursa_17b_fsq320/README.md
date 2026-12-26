# URSA-1.7B-FSQ320 on MLU590

URSA generates video from text using its own transformer, Cosmos FSQ autoencoder, and kinetic scheduler. The runner downloads the pinned checkpoint from Hugging Face and runs the FP16 pipeline on one MLU590. It adds the same `motion=9.0,` prompt prefix as the A100 entry. [Checkpoint](https://huggingface.co/BAAI/URSA-1.7B-FSQ320/tree/2e144d3898adc01b1767030108fedacf571ee52b)

```sh
bash tianyi/platforms/MLU_590/ursa_17b_fsq320/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ursa.mp4
```

The VBench evaluation uses 15 prompts. Each clip has 49 frames at 512 × 320 and 12 fps, with 50 steps and guidance 7. The archived scores were **0.745683** on MLU590 and **0.746380** on A100. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ursa_17b_fsq320
```
