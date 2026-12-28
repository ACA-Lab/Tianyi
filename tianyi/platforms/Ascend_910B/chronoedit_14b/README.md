# ChronoEdit 14B on Ascend 910B

[ChronoEdit](https://huggingface.co/nvidia/ChronoEdit-14B-Diffusers/tree/26b33e0d056203dc30c733ad02b86ac225eb17d5) resizes the input to 768 × 512 and saves the last of five frames.

```sh
bash tianyi/platforms/Ascend_910B/chronoedit_14b/run.sh \
  --image /workspace/docs/examples/castle.jpg \
  --prompt "Turn the castle into a watercolor painting." \
  --seed 42 --output /outputs/edited.png
```

Evaluate all 50 [ImgEdit](../../../../evaluation/imgedit/) requests.

```sh
python3 -m evaluation.imgedit.evaluate_ascend910b --model chronoedit_14b
```
