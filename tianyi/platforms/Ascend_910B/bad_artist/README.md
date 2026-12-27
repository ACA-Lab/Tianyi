# Bad Artist on Ascend 910B

The runner downloads the [Bad Artist embedding](https://huggingface.co/nick-x-hacker/bad-artist) and [Valorant Diffusion](https://huggingface.co/ItsJayQz/Valorant_Diffusion). GenEval leaves the negative prompt empty.

```bash
bash tianyi/platforms/Ascend_910B/bad_artist/run.sh --prompt 'a castle on a hill' --negative-prompt 'sketch by bad-artist' --seed 42 --output /outputs/castle.png
python3 -m evaluation.geneval.evaluate_ascend910b --model bad_artist
```
