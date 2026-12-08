# pic2cal-models

Model files that the Pic2Cal Android app downloads on demand for its on-device
**plate scanner** (Settings → Food analysis → On device → Plate scanner). No app code.

How the scanner works: SlimSAM cuts the photo into objects (one click per point of an
8×8 grid), CLIP checks each object is food and names it from a list of ~1,400 foods,
and the app looks up calories and macros in USDA FoodData Central (FNDDS, public domain).

| File (`plate-scanner/v1/`) | What it is | Input → output | License of the weights |
|---|---|---|---|
| `slimsam50_encoder_int8.tflite` | SlimSAM-50 image encoder ([nielsr/slimsam-50-uniform](https://huggingface.co/nielsr/slimsam-50-uniform)) | `[1,3,1024,1024]` ImageNet-normalised, longest side 1024, padded right/bottom → `[1,256,64,64]` | Apache-2.0 |
| `slimsam50_decoder_int8.tflite` | SlimSAM prompt encoder + mask decoder, one positive click, best of 3 masks | embeddings + click `[1,1,1,2]` (x,y in 1024 space) → mask logits `[1,256,256]`, IoU score `[1]` | Apache-2.0 |
| `clip_vitb16_laion2b_int8.tflite` | OpenCLIP ViT-B/16 image tower, `laion2b_s34b_b88k` | `[1,3,224,224]` CLIP-normalised → L2-normalised embedding `[1,512]` | MIT (OpenCLIP) |

`food_text_b16.f16` holds the CLIP text embeddings (fp16, 512 per row) of every food in
`food_vocab.tsv` (same order), followed by 13 food-gate prompts. The app ships the same
`food_vocab.tsv`; rebuild both together.

All three models are int8 weight-only (dynamic range) quantised with ai-edge-quantizer. SHA-256 sums
are in `plate-scanner/v1/SHA256SUMS`; the app checks them after download.

`tools/` has the scripts that made them (conversion with litert-torch, the food list and text
embeddings, and `pipeline.py`, a Python reference of what the app does).
