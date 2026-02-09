"""
Export YOLO text detector (manga bubble detection) and Manga OCR models (kha-white/manga-ocr-base) to ONNX INT8.

Sources:
  - huyvux3005/manga109-segmentation-bubble (YOLOv11n-seg used as detector)
  - kha-white/manga-ocr-base (ViT-GPT2 used as OCR)

Produces 4 models + vocab:
  - textdetector.onnx       (~3MB, INT8)
  - encoder.onnx           (~85MB, INT8)
  - decoder_first.onnx     (~28MB, INT8)
  - decoder_with_past.onnx (~26MB, INT8)
  - vocab.txt              (6144 tokens)

Usage:
  python export.py
"""

import os
import shutil
import torch
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer, VisionEncoderDecoderModel
from ultralytics import YOLO


class DecoderFirst(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, input_ids, encoder_hidden_states):
        out = self.decoder(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            use_cache=True,
        )
        # Flatten past_key_values per ONNX
        past = []
        for layer_past in out.past_key_values:
            past.extend(layer_past)  # 4 tensors per layer
        return out.logits, *past


class DecoderWithPast(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, input_ids, encoder_hidden_states, *past_flat):
        # Reconstruct past_key_values from flat list
        past_key_values = []
        for i in range(0, len(past_flat), 4):
            past_key_values.append(tuple(past_flat[i:i+4]))
        past_key_values = tuple(past_key_values)

        out = self.decoder(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            past_key_values=past_key_values,
            use_cache=True,
        )

        past = []
        for layer_past in out.past_key_values:
            past.extend(layer_past)
        return out.logits, *past


def main():
    os.makedirs("output", exist_ok=True)
    os.makedirs("tmp", exist_ok=True)

    model = VisionEncoderDecoderModel.from_pretrained(
        "kha-white/manga-ocr-base"
    )
    model.eval()

    torch.onnx.export(
        model.encoder,
        torch.randn(1, 3, 224, 224),
        "tmp/encoder.onnx",
        input_names=["pixel_values"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "last_hidden_state": {0: "batch"},
        },
        opset_version=14,
        dynamo=False,
    )

    torch.onnx.export(
        DecoderFirst(model.decoder),
        (
            torch.tensor([[1]]),
            torch.randn(1, 197, 768)
        ),
        "tmp/decoder_first.onnx",
        input_names=["input_ids", "encoder_hidden_states"],
        output_names=["logits"] + [f"present_{i}" for i in range(8)],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "encoder_hidden_states": {0: "batch", 1: "encoder_seq"},
            "logits": {0: "batch", 1: "sequence"},
            **{f"present_{i}": {0: "batch", 2: "seq_length"} for i in range(8)}
        },
        opset_version=14,
        dynamo=False,
    )

    dummy_past = []
    for _ in range(2):  # 2 layers
        dummy_past.append(torch.randn(1, 12, 5, 64))    # self key
        dummy_past.append(torch.randn(1, 12, 5, 64))    # self value
        # cross key (encoder seq)
        dummy_past.append(torch.randn(1, 12, 197, 64))
        dummy_past.append(torch.randn(1, 12, 197, 64))  # cross value

    torch.onnx.export(
        DecoderWithPast(model.decoder),
        (
            torch.tensor([[1]]),
            torch.randn(1, 197, 768),
            *dummy_past
        ),
        "tmp/decoder_with_past.onnx",
        input_names=["input_ids", "encoder_hidden_states"] +
        [f"past_{i}" for i in range(8)],
        output_names=["logits"] + [f"present_{i}" for i in range(8)],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "encoder_hidden_states": {0: "batch", 1: "encoder_seq"},
            "logits": {0: "batch", 1: "sequence"},
            # Self-attention cache: decoder sequence cresce
            "past_0": {0: "batch", 2: "past_decoder_seq"},
            "past_1": {0: "batch", 2: "past_decoder_seq"},
            "past_4": {0: "batch", 2: "past_decoder_seq"},
            "past_5": {0: "batch", 2: "past_decoder_seq"},
            # Cross-attention cache: encoder sequence fissa
            "past_2": {0: "batch", 2: "encoder_seq"},
            "past_3": {0: "batch", 2: "encoder_seq"},
            "past_6": {0: "batch", 2: "encoder_seq"},
            "past_7": {0: "batch", 2: "encoder_seq"},
            # Output present
            "present_0": {0: "batch", 2: "total_decoder_seq"},
            "present_1": {0: "batch", 2: "total_decoder_seq"},
            "present_4": {0: "batch", 2: "total_decoder_seq"},
            "present_5": {0: "batch", 2: "total_decoder_seq"},
            "present_2": {0: "batch", 2: "encoder_seq"},
            "present_3": {0: "batch", 2: "encoder_seq"},
            "present_6": {0: "batch", 2: "encoder_seq"},
            "present_7": {0: "batch", 2: "encoder_seq"},
        },
        opset_version=14,
        dynamo=False,
    )

    model_path = hf_hub_download(
        repo_id="huyvux3005/manga109-segmentation-bubble",
        filename="best.pt"
    )
    model = YOLO(model_path)

    onnx_path = model.export(
        format="onnx",
        imgsz=640,
        nms=False,
        simplify=True,
        opset=17
    )

    quantize_dynamic(
        "tmp/encoder.onnx",
        "output/encoder.onnx",
        weight_type=QuantType.QInt8,
        op_types_to_quantize=['MatMul']
    )
    quantize_dynamic(
        "tmp/decoder_first.onnx",
        "output/decoder_first.onnx",
        weight_type=QuantType.QInt8
    )
    quantize_dynamic(
        "tmp/decoder_with_past.onnx",
        "output/decoder_with_past.onnx",
        weight_type=QuantType.QInt8
    )
    quantize_dynamic(
        model_input=onnx_path,
        model_output="output/textdetector.onnx",
        weight_type=QuantType.QUInt8,
        per_channel=False,
        reduce_range=False
    )

    tokenizer = AutoTokenizer.from_pretrained("kha-white/manga-ocr-base")
    tokenizer.save_pretrained("tmp")
    os.rename("tmp/vocab.txt", "output/vocab.txt")
    shutil.rmtree("tmp")


if __name__ == "__main__":
    main()
