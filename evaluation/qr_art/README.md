# QR-art payload recovery

```bash
python3 evaluation/qr_art/evaluate.py
```

The benchmark creates 100 synthetic version-7 QR codes at correction level H. Each encodes a distinct `example.org` URL derived from its position. All samples use the same billboard prompt and seeds 42–141. The archived run assigned two 50-image shards to two A100s, with one GPU per image. This launcher runs the complete set on one A100 using the existing CUDA 12.4 image.

The evaluator uses OpenCV 4.11.0 to decode each full 768 × 768 output and compares the decoded string with the expected URL. The archived exact-match rate was **0.11**, the detection rate was **0.51**, and all 100 images were valid RGB outputs. This protocol measures recoverable QR payloads for one prompt.
