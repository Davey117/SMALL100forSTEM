# SMaLL-100 English -> Yoruba STEM Translator

This repository contains a starter implementation for your Chapter 3 pipeline:

- Corpus preprocessing with Unicode NFC normalization
- 80/10/10 train/validation/test split
- Fine-tuning script for SMaLL-100-style seq2seq translation
- Offline CLI inference

## 1) Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Prepare dataset

```bash
python scripts/prepare_data.py \
  --input_csv dataset.csv \
  --output_dir data/processed \
  --seed 42
```

## 3) Train/fine-tune

```bash
python scripts/train_small100.py \
  --data_dir data/processed \
  --model_name alirezamsh/small100 \
  --output_dir artifacts/small100-stem-yo \
  --src_lang en \
  --tgt_lang yo
```

## 4) Offline inference

```bash
python scripts/infer.py \
  --model_dir artifacts/small100-stem-yo \
  --src_lang en \
  --tgt_lang yo \
  --text "Force is equal to mass multiplied by acceleration."
```

## 5) Quantize for low-RAM laptops (INT8)

```bash
python scripts/quantize_model.py \
  --model_dir artifacts/small100-stem-yo \
  --output_dir artifacts/small100-stem-yo-int8
```

Then run inference from the quantized folder:

```bash
python scripts/infer.py \
  --model_dir artifacts/small100-stem-yo-int8 \
  --src_lang en \
  --tgt_lang yo \
  --text "Force is equal to mass multiplied by acceleration." \
  --num_beams 1 \
  --max_new_tokens 96
```

`infer.py` automatically detects `quantized_state_dict.pt` and loads the INT8 model path.

## 6) Run Local PyQt5 UI (INT8)

```bash
python scripts/pyqt5_runner.py \
  --model_dir small100_stem_yo_int8_deploy/artifacts/small100-stem-yo-int8 \
  --src_lang en \
  --tgt_lang yo \
  --num_beams 1 \
  --max_new_tokens 96
```

If tonal characters render incorrectly on Linux, install a Unicode font such as Noto Sans.

## Notes

- Hyperparameters default to your Chapter 3 values:
  - learning rate: `5e-5`
  - batch size: `16`
  - epochs: `15`
  - early stopping patience: `3`
- If your selected checkpoint uses different language tags, pass `--src_lang` and `--tgt_lang` accordingly.
