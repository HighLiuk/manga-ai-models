# CLAUDE.md

## Panoramica

Repository per esportare modelli ONNX INT8 ottimizzati per inferenza on-device (Android) di OCR e text detection su manga giapponesi.

## Struttura

- **`export_ocr.py`** — Esporta i 3 modelli OCR (encoder + 2 decoder con KV-cache) da `kha-white/manga-ocr-base` a ONNX INT8
- **`export_text_detector.py`** — Esporta un modello YOLO di text detection a ONNX INT8
- **`output/`** — Directory di output per i modelli esportati
- **`images/`** — Immagini di calibrazione (non tracciate da git)

## Comandi

```bash
# Setup
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt

# Export OCR (encoder ~85MB, decoder_first ~28MB, decoder_with_past ~26MB, vocab.txt)
python export_ocr.py

# Export text detector (~3.2MB)
python export_text_detector.py --model path/to/best.pt
```

## Pipeline Export

Tutti i modelli seguono la stessa pipeline:
1. Download del modello sorgente (HuggingFace per OCR, checkpoint .pt per YOLO)
2. Export ONNX FP32 (opset 14)
3. Graph optimization (ViT fusion per l'encoder)
4. Dynamic quantization INT8 (`onnxruntime.quantization`)
5. Patch compatibilità Android (IR version 8, opset 13)

## Modelli Prodotti

| File | Size | Input | Output |
|------|------|-------|--------|
| `encoder.onnx` | ~85MB | `pixel_values` [1,3,224,224] normalizzato `(px/255-0.5)/0.5` | `last_hidden_state` [1,197,768] |
| `decoder_first.onnx` | ~28MB | `input_ids` (START=2), `encoder_hidden_states` | `logits` [1,1,6144] + 8 past KV tensors |
| `decoder_with_past.onnx` | ~26MB | `input_ids`, `encoder_hidden_states`, `past_0..7` | `logits` [1,1,6144] + 8 present KV tensors |
| `textdetector.onnx` | ~3.2MB | `images` [1,3,640,640] normalizzato 0-1 | [1,5,8400] (xc, yc, w, h, confidence) |
| `vocab.txt` | ~24KB | — | 6144 token (BERT tokenizer) |

## Dipendenze Chiave

- Python 3.11+
- torch, transformers (per manga-ocr-base)
- ultralytics (per YOLO text detector)
- onnx, onnxruntime (export e quantizzazione)

## Note

- I modelli esportati vanno copiati nella cartella assets dell'app Android
- L'encoder usa ViT graph fusion (12 heads, 768 hidden) prima della quantizzazione
- I decoder usano KV-cache: `decoder_first` genera il primo token, `decoder_with_past` i successivi (max 40)
- Il text detector usa NMS post-processing lato app (confidence 0.5, IoU 0.45)
