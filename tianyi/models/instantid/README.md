# InstantID

InstantID conditions SDXL on a face embedding and keypoints. Each request uses one A100 with FP16, 25 steps, guidance 5 and 768 × 768 output. The pinned public revision reproduces the archived ControlNet and IP Adapter files. [Author code](https://github.com/instantX-research/InstantID/tree/2145b67f9607da6234702063692330185f374486) · [Weights and settings](config.json)

Example input · [portrait.jpg](portrait.jpg)

```bash
bash tianyi/models/instantid/run.sh --image /workspace/tianyi/models/instantid/portrait.jpg \
    --prompt 'A studio portrait in soft light' --output /outputs/portrait.png
python3 evaluation/coco_face_identity/evaluate.py --model instantid
```

The evaluation uses 100 COCO val2014 person captions and the author's fixed example face. The archived coverage-adjusted cosine was **0.7939631474224821** with a detected face in all 100 outputs. The archived run split the requests across eight A100s. Set `GPU_ID=0,1,2,3,4,5,6,7` to reproduce that layout. [COCO Captions](https://cocodataset.org/#captions-2015)
