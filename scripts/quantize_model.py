#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def file_size_mb(path: Path) -> float:
    if not path.exists() or not path.is_file():
        return 0.0
    return path.stat().st_size / (1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description="Export a dynamic INT8 quantized model for CPU inference.")
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from: {args.model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(args.model_dir))
    model.eval()

    print("Applying dynamic INT8 quantization on Linear layers...")
    quantized_model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

    # Save tokenizer and configs so infer.py can load model metadata from output_dir.
    tokenizer.save_pretrained(str(args.output_dir))
    model.config.save_pretrained(str(args.output_dir))
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.save_pretrained(str(args.output_dir))

    quantized_state_path = args.output_dir / "quantized_state_dict.pt"
    torch.save(quantized_model.state_dict(), quantized_state_path)

    base_safetensors = args.model_dir / "model.safetensors"
    stats = {
        "base_model_safetensors_mb": round(file_size_mb(base_safetensors), 2),
        "quantized_state_dict_mb": round(file_size_mb(quantized_state_path), 2),
        "quantization": "dynamic_int8_linear",
    }
    with (args.output_dir / "quantization_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("Quantized export complete")
    print(json.dumps(stats, indent=2))
    print(f"Saved quantized model to: {args.output_dir}")


if __name__ == "__main__":
    main()
