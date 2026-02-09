# CLAUDE.md

## Overview

Repository for exporting ONNX INT8 optimized models for on-device inference (Android) of OCR and text detection on Japanese manga.

## Structure

- **`export.py`** — Exports all models (3 OCR + 1 text detector) to ONNX INT8 in a single run
- **`output/`** — Output directory for exported models
- **`tmp/`** — Intermediate FP32 files (gitignored)
- **`pyproject.toml`** — Dependencies managed with uv

## Commands

```bash
# Setup
uv venv && source .venv/bin/activate
uv sync

# Export all models
python export.py
```

## Export Pipeline

All models follow the same pipeline:
1. Download source model from HuggingFace (manga-ocr-base for OCR, manga109-segmentation-bubble for YOLO)
2. ONNX FP32 export (opset 14 for OCR, opset 17 for YOLO)
3. Dynamic quantization INT8 (`onnxruntime.quantization`)
4. Output to `output/`

## Exported Models

| File | Size | Input | Output |
|------|------|-------|--------|
| `encoder.onnx` | ~85MB | `pixel_values` [1,3,224,224] normalized `(px/255-0.5)/0.5` | `last_hidden_state` [1,197,768] |
| `decoder_first.onnx` | ~28MB | `input_ids` (START=2), `encoder_hidden_states` | `logits` [1,1,6144] + 8 past KV tensors |
| `decoder_with_past.onnx` | ~26MB | `input_ids`, `encoder_hidden_states`, `past_0..7` | `logits` [1,1,6144] + 8 present KV tensors |
| `textdetector.onnx` | ~3.2MB | `images` [1,3,640,640] normalized 0-1 | [1,5,8400] (xc, yc, w, h, confidence) |
| `vocab.txt` | ~24KB | — | 6144 tokens (BERT tokenizer) |

## Key Dependencies

- Python 3.11+
- torch, transformers (for manga-ocr-base)
- ultralytics (for YOLO text detector)
- onnx, onnxruntime (export and quantization)

## Notes

- Exported models should be copied to the Android app's assets folder
- The encoder uses ViT architecture (12 heads, 768 hidden)
- Decoders use KV-cache: `decoder_first` generates the first token, `decoder_with_past` generates subsequent tokens (max 40)
- The text detector uses NMS post-processing on the app side (confidence 0.5, IoU 0.45)
