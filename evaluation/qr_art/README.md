# QR-art payload recovery

```bash
python3 evaluation/qr_art/evaluate.py
```

The benchmark creates 100 synthetic version-7 QR codes at correction level H. Each encodes a distinct `example.org` URL derived from its position. All samples use the same billboard prompt and seeds 42–141. The archived run assigned two 50-image shards to two A100s, with one GPU per image. This launcher runs the complete set on one A100 using the existing CUDA 12.4 image.

The evaluator uses OpenCV 4.11.0 to decode each full 768 × 768 output and compares the decoded string with the expected URL. The archived exact-match rate was **0.11**, the detection rate was **0.51**, and all 100 images were valid RGB outputs. This protocol measures recoverable QR payloads for one prompt.

## SD 1.5 with a QR condition

```bash
python3 evaluation/qr_art/evaluate.py --model qrcode_controlnet_sd15
```

The text-to-image pipeline generates 10 images with seeds 512000–512009. The first sample is reported separately because it was used to choose decoder preprocessing. OpenCV scores the other nine both directly and after grayscale conversion, thresholding at 128, polarity inversion, and adding a 48-pixel white border. The archived exact-match rates were **0/9 direct** and **6/9 after preprocessing**. The launcher uses the same QR encoder as the SD 2.1 benchmark. All 10 bitmaps match the archive produced with qrcode 8.2.
