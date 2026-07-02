#!/usr/bin/env python3
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import torch
from PyQt5 import QtCore, QtGui, QtWidgets
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer


def load_model(model_dir: Path):
    quantized_state = model_dir / "quantized_state_dict.pt"

    if quantized_state.exists():
        config = AutoConfig.from_pretrained(str(model_dir))
        model = AutoModelForSeq2SeqLM.from_config(config)
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        state_dict = torch.load(quantized_state, map_location="cpu")
        model.load_state_dict(state_dict)
        return model

    return AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))


def load_tokenizer(model_dir: Path):
    try:
        return AutoTokenizer.from_pretrained(str(model_dir))
    except Exception as exc:
        cfg_path = model_dir / "tokenizer_config.json"
        if not cfg_path.exists():
            raise

        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

        # Some exports store this as a list, but recent transformers expects a dict.
        if isinstance(cfg.get("extra_special_tokens"), list):
            cfg["extra_special_tokens"] = {}
            with cfg_path.open("w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            return AutoTokenizer.from_pretrained(str(model_dir))

        raise exc


class TranslatorEngine:
    def __init__(self, model_dir: Path, src_lang: str, tgt_lang: str):
        self.model_dir = model_dir
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

        self.tokenizer = load_tokenizer(model_dir)
        self.model = load_model(model_dir)
        self.model.eval()

        if hasattr(self.model, "generation_config") and hasattr(self.model.generation_config, "max_length"):
            self.model.generation_config.max_length = None

        if hasattr(self.tokenizer, "src_lang"):
            self.tokenizer.src_lang = src_lang
        if hasattr(self.tokenizer, "tgt_lang"):
            self.tokenizer.tgt_lang = tgt_lang

        self.forced_bos_token_id = None
        if hasattr(self.tokenizer, "get_lang_id"):
            try:
                self.forced_bos_token_id = self.tokenizer.get_lang_id(tgt_lang)
            except Exception:
                self.forced_bos_token_id = None

    def translate(self, text: str, max_new_tokens: int, num_beams: int) -> str:
        text = text.strip()
        if not text:
            return ""

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                forced_bos_token_id=self.forced_bos_token_id,
            )

        output = self.tokenizer.decode(generated[0], skip_special_tokens=True)
        output = re.sub(r"__\w+__\s*", "", output)
        return unicodedata.normalize("NFC", output).strip()


class TranslateWorker(QtCore.QObject):
    finished = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, engine: TranslatorEngine, text: str, max_new_tokens: int, num_beams: int):
        super().__init__()
        self.engine = engine
        self.text = text
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams

    @QtCore.pyqtSlot()
    def run(self):
        try:
            result = self.engine.translate(self.text, self.max_new_tokens, self.num_beams)
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class TranslatorWindow(QtWidgets.QWidget):
    def __init__(self, engine: TranslatorEngine, max_new_tokens: int, num_beams: int):
        super().__init__()
        self.engine = engine
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams

        self.thread = None
        self.worker = None

        self._build_ui()

    def _build_ui(self):
        self.setWindowTitle("SMaLL-100 STEM Translator (Offline INT8)")
        self.resize(900, 560)

        base_font = QtGui.QFont("Noto Sans", 11)
        self.setFont(base_font)

        layout = QtWidgets.QVBoxLayout(self)

        input_label = QtWidgets.QLabel("English Input")
        self.input_box = QtWidgets.QTextEdit()
        self.input_box.setPlaceholderText("Type an English STEM sentence here...")

        btn_row = QtWidgets.QHBoxLayout()
        self.translate_btn = QtWidgets.QPushButton("Translate")
        self.clear_btn = QtWidgets.QPushButton("Clear")
        btn_row.addWidget(self.translate_btn)
        btn_row.addWidget(self.clear_btn)

        output_label = QtWidgets.QLabel("Yoruba Output")
        self.output_box = QtWidgets.QTextEdit()
        self.output_box.setReadOnly(True)

        self.status_label = QtWidgets.QLabel("Status: Ready")

        layout.addWidget(input_label)
        layout.addWidget(self.input_box)
        layout.addLayout(btn_row)
        layout.addWidget(output_label)
        layout.addWidget(self.output_box)
        layout.addWidget(self.status_label)

        self.translate_btn.clicked.connect(self.on_translate_clicked)
        self.clear_btn.clicked.connect(self.on_clear_clicked)

    def on_translate_clicked(self):
        text = self.input_box.toPlainText().strip()
        if not text:
            self.status_label.setText("Status: Enter text first")
            return

        self.translate_btn.setEnabled(False)
        self.status_label.setText("Status: Translating...")

        self.thread = QtCore.QThread(self)
        self.worker = TranslateWorker(self.engine, text, self.max_new_tokens, self.num_beams)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.on_translation_done)
        self.worker.failed.connect(self.on_translation_error)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)

        self.thread.start()

    def on_translation_done(self, result: str):
        self.output_box.setPlainText(result)
        self.status_label.setText("Status: Translation completed")
        self.translate_btn.setEnabled(True)

    def on_translation_error(self, error_msg: str):
        self.output_box.setPlainText(f"Translation failed.\n\n{error_msg}")
        self.status_label.setText("Status: Failed")
        self.translate_btn.setEnabled(True)

    def on_clear_clicked(self):
        self.input_box.clear()
        self.output_box.clear()
        self.status_label.setText("Status: Ready")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run local PyQt5 UI for offline English->Yoruba STEM translation.")
    parser.add_argument(
        "--model_dir",
        type=Path,
        default=Path("small100_stem_yo_int8_deploy/artifacts/small100-stem-yo-int8"),
        help="Path to model folder (quantized or full).",
    )
    parser.add_argument("--src_lang", type=str, default="en")
    parser.add_argument("--tgt_lang", type=str, default="yo")
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--num_beams", type=int, default=1)
    args = parser.parse_args()

    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    app = QtWidgets.QApplication(sys.argv)
    engine = TranslatorEngine(args.model_dir, args.src_lang, args.tgt_lang)
    window = TranslatorWindow(engine, args.max_new_tokens, args.num_beams)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
