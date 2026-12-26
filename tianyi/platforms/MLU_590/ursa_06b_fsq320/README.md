# URSA-0.6B-FSQ320 on MLU590

[URSA-0.6B-FSQ320](https://huggingface.co/BAAI/URSA-0.6B-FSQ320/tree/2440a09773270ad8ff1f11ba02185a48c5e9de30) generates video by sampling discrete visual tokens. The runner adds `motion=9.0, ` to each prompt and uses the [A100 settings](../../../models/ursa_06b_fsq320/config.json) for 50 steps with guidance 7. Each clip contains 49 frames at 512 × 320 and 12 fps.

## Inference

The first run downloads the weights from Hugging Face. The seed determines the initial token IDs using the A100 Philox sequence. The MLU generator handles subsequent sampling.

```sh
bash tianyi/platforms/MLU_590/ursa_06b_fsq320/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ursa_06b_fsq320/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ursa_06b_fsq320
```

The MLU generates 15 clips with seeds 42 through 56. VBench scores them on CPU. The mean across 16 dimensions was 0.682590 on MLU590 and 0.677252 on A100.
