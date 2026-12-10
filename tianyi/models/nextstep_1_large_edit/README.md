# NextStep-1-Large-Edit

Edit one image with the [StepFun native checkpoint](https://huggingface.co/stepfun-ai/NextStep-1-Large-Edit/tree/bac0d9ff590906759a41292124c3b7fe6979b689). The A100 run used BF16, the author's 512 × 512 crop, 50 sampling steps and one image token before the edit instruction. [Generation settings](config.json)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/nextstep_1_large_edit/run.sh --image /workspace/tianyi/models/nextstep_1_large_edit/castle.jpg --prompt 'Transfer the image into a hand-sculpted claymation style.' --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/imgedit/evaluate.py --model nextstep_1_large_edit
```

The archived ImgEdit50 run completed 50 images. The raw Judge mean was **3.39/5**, normalized to **0.678**. The Judge reported 16 score-order violations, which are retained in the scoring records.
