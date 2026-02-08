# Manga AI Models

Script Python per esportare in formato ONNX INT8 i modelli di inferenza usati dall'app Android [manga-ocr-android](../android/).

## Modelli

| Modello | Dimensione | Input | Output | Fonte |
|---------|-----------|-------|--------|-------|
| `encoder.onnx` | ~85 MB | `pixel_values` [1,3,224,224] | `last_hidden_state` [1,197,768] | [manga-ocr-base](https://huggingface.co/kha-white/manga-ocr-base) |
| `decoder_first.onnx` | ~28 MB | `input_ids`, `encoder_hidden_states` | `logits` + 8 KV-cache tensors | " |
| `decoder_with_past.onnx` | ~26 MB | `input_ids`, `encoder_hidden_states`, `past_0..7` | `logits` + 8 KV-cache tensors | " |
| `textdetector.onnx` | ~3.2 MB | `images` [1,3,640,640] | [1,5,8400] (xc,yc,w,h,conf) | YOLOv11 fine-tuned |
| `vocab.txt` | ~24 KB | — | — | manga-ocr-base tokenizer |

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

## Utilizzo

### OCR (encoder + 2 decoder)

```bash
python export_ocr.py
```

Scarica automaticamente `kha-white/manga-ocr-base` da HuggingFace, esporta i 3 modelli ONNX FP32, applica ViT graph fusion sull'encoder, quantizza tutto a INT8 e salva in `output/`.

Opzioni:

```
--output-dir DIR    Directory di output (default: output/)
--keep-intermediate Mantieni i file FP32 intermedi
```

### Text Detector

```bash
python export_text_detector.py --model path/to/best.pt
```

Esporta un modello YOLO (.pt) a ONNX INT8 con input 640x640.

Opzioni:

```
--model PATH    Path al checkpoint YOLO .pt (obbligatorio)
--output-dir DIR  Directory di output (default: output/)
--imgsz INT     Dimensione input (default: 640)
```

## Pipeline

```
HuggingFace / YOLO checkpoint
  → ONNX export (FP32, opset 14)
  → Graph optimization (ViT fusion per encoder)
  → Dynamic quantization INT8
  → Android compatibility patch (IR v8, opset 13)
  → output/*.onnx
```

I modelli finali vanno copiati in `android/app/src/main/assets/models/`.

## Licenza

MIT
