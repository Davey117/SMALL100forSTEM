#!/usr/bin/env python3
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer


def load_model(model_dir: str):
    model_path = Path(model_dir)
    quantized_state = model_path / "quantized_state_dict.pt"

    # If a quantized state exists, build from config and load INT8 weights.
    if quantized_state.exists():
        config = AutoConfig.from_pretrained(model_dir)
        model = AutoModelForSeq2SeqLM.from_config(config)
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        state_dict = torch.load(quantized_state, map_location="cpu")
        model.load_state_dict(state_dict)
        return model

    return AutoModelForSeq2SeqLM.from_pretrained(model_dir)


def load_tokenizer(model_dir: str):
    try:
        return AutoTokenizer.from_pretrained(model_dir)
    except Exception as exc:
        cfg_path = Path(model_dir) / "tokenizer_config.json"
        if not cfg_path.exists():
            raise

        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

        # Some exports store this as a list, but recent transformers expects a dict.
        if isinstance(cfg.get("extra_special_tokens"), list):
            cfg["extra_special_tokens"] = {}
            with cfg_path.open("w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            return AutoTokenizer.from_pretrained(model_dir)

        raise exc


def clean_translation_text(text: str) -> str:
    # Remove language tags leaked by multilingual decoders (e.g. __yo__, __en__).
    text = re.sub(r"__\w+__\s*", "", text)
    return unicodedata.normalize("NFC", text).strip()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Offline inference for fine-tuned English->Yoruba model.")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--src_lang", type=str, default="en")
    parser.add_argument("--tgt_lang", type=str, default="yo")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--num_beams", type=int, default=4)
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model_dir)
    model = load_model(args.model_dir)
    model.eval()

    # Avoid duplicate length controls from model defaults when using max_new_tokens.
    if hasattr(model, "generation_config") and hasattr(model.generation_config, "max_length"):
        model.generation_config.max_length = None

    if hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = args.src_lang

    if hasattr(tokenizer, "tgt_lang"):
        tokenizer.tgt_lang = args.tgt_lang

    forced_bos_token_id = None
    if hasattr(tokenizer, "get_lang_id"):
        try:
            forced_bos_token_id = tokenizer.get_lang_id(args.tgt_lang)
        except Exception:
            forced_bos_token_id = None

    inputs = tokenizer(args.text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            early_stopping=True,
            forced_bos_token_id=forced_bos_token_id,
        )

    output = tokenizer.decode(generated[0], skip_special_tokens=True)
    output = clean_translation_text(output)
    print(output)


if __name__ == "__main__":
    main()
