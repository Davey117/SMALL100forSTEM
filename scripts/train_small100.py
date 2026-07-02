#!/usr/bin/env python3
import argparse
import inspect
import json
from pathlib import Path

import evaluate
import numpy as np
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def maybe_configure_lang_tokens(tokenizer, model, src_lang: str, tgt_lang: str):
    if hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = src_lang

    if hasattr(tokenizer, "tgt_lang"):
        tokenizer.tgt_lang = tgt_lang

    # Validate language codes early for multilingual tokenizers.
    if hasattr(tokenizer, "lang_code_to_token"):
        available_langs = set(tokenizer.lang_code_to_token.keys())
        missing = [lang for lang in (src_lang, tgt_lang) if lang not in available_langs]
        if missing:
            sample_langs = ", ".join(sorted(list(available_langs))[:20])
            raise ValueError(
                "Invalid language code(s): "
                f"{', '.join(missing)}. "
                "Use language codes supported by the tokenizer. "
                f"Examples: {sample_langs}"
            )

    forced_bos_token_id = None
    if hasattr(tokenizer, "get_lang_id"):
        try:
            forced_bos_token_id = tokenizer.get_lang_id(tgt_lang)
        except Exception:
            forced_bos_token_id = None

    if forced_bos_token_id is not None and hasattr(model.config, "forced_bos_token_id"):
        model.config.forced_bos_token_id = forced_bos_token_id


def main():
    parser = argparse.ArgumentParser(description="Fine-tune SMaLL-100 on STEM English-Yoruba data.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model_name", type=str, default="alirezamsh/small100")
    parser.add_argument("--output_dir", type=Path, default=Path("artifacts/small100-stem-yo"))
    parser.add_argument("--src_lang", type=str, default="en")
    parser.add_argument("--tgt_lang", type=str, default="yo")
    parser.add_argument("--max_source_length", type=int, default=128)
    parser.add_argument("--max_target_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    args = parser.parse_args()

    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    val_rows = load_jsonl(args.data_dir / "validation.jsonl")
    test_rows = load_jsonl(args.data_dir / "test.jsonl")

    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)
    test_ds = Dataset.from_list(test_rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    maybe_configure_lang_tokens(tokenizer, model, args.src_lang, args.tgt_lang)

    def preprocess(batch):
        model_inputs = tokenizer(
            batch["source"],
            max_length=args.max_source_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target"],
            max_length=args.max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_ds.map(preprocess, batched=True, remove_columns=["source", "target"])
    tokenized_val = val_ds.map(preprocess, batched=True, remove_columns=["source", "target"])
    tokenized_test = test_ds.map(preprocess, batched=True, remove_columns=["source", "target"])

    bleu = evaluate.load("sacrebleu")
    rouge = evaluate.load("rouge")
    meteor = evaluate.load("meteor")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [label.strip() for label in decoded_labels]

        bleu_score = bleu.compute(
            predictions=decoded_preds,
            references=[[label] for label in decoded_labels],
        )["score"]
        rouge_scores = rouge.compute(predictions=decoded_preds, references=decoded_labels)
        meteor_score = meteor.compute(predictions=decoded_preds, references=decoded_labels)["meteor"]

        return {
            "bleu": bleu_score,
            "rougeL": rouge_scores["rougeL"],
            "meteor": meteor_score,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        predict_with_generate=True,
        logging_steps=20,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        report_to="none",
    )

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_train,
        "eval_dataset": tokenized_val,
        "data_collator": DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    }

    trainer_init_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "tokenizer" in trainer_init_params:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_init_params:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    trainer.train()

    test_metrics = trainer.evaluate(tokenized_test)
    print("Test metrics:")
    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved model and tokenizer to: {args.output_dir}")


if __name__ == "__main__":
    main()
