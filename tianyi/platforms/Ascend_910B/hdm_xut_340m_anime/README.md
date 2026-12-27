# HDM XUT 340M Anime on Ascend 910B

Generate a 512 × 512 image with the [HDM XUT checkpoint](https://huggingface.co/KBlueLeaf/HDM-xut-340M-anime).

```sh
bash tianyi/platforms/Ascend_910B/hdm_xut_340m_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/) uses 100 prompts and 50 steps per image. The A100 run did not record its TREAD seed. The 910B run used seed 42 for the token permutations.

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model hdm_xut_340m_anime
```
