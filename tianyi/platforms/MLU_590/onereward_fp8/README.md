# OneReward FP8 on MLU590

OneReward FP8 edits an image with the author's FLUX Fill pipeline. The FP8 transformer is loaded as BF16. A white mask makes the entire image editable. The archived configuration uses 50 denoising steps, guidance 1 and true CFG 4 at 1024 × 1024. Access to the FLUX.1 Fill base requires accepting its license on Hugging Face. [Pinned weights](../../../models/onereward_fp8/README.md)

## Inference

Example input · [castle.jpg](../../../models/onereward_fp8/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/onereward_fp8/run.sh \
  --image /workspace/tianyi/models/onereward_fp8/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model onereward_fp8
```

The evaluator runs ImgEdit Judge on the 50 generated images. The matched archive scored 0.506 on MLU590 and 0.490 on A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
