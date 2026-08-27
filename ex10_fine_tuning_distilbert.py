"""
Ex. No: 10
FINE-TUNING A PRE-TRAINED LANGUAGE MODEL FOR A DOMAIN-SPECIFIC APPLICATION

Aim:
To fine-tune a pre-trained language model (DistilBERT) on a domain-specific
labelled dataset for a text-classification task.
"""

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import numpy as np
from sklearn.metrics import accuracy_score

# 1. Load a domain-specific dataset (example: IMDB movie reviews)
print("Loading IMDB dataset...")
dataset = load_dataset("imdb")
small_train = dataset["train"].shuffle(seed=42).select(range(2000))
small_test = dataset["test"].shuffle(seed=42).select(range(500))

# 2. Tokenize
print("Tokenizing dataset with distilbert-base-uncased tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

train_ds = small_train.map(tokenize, batched=True)
test_ds = small_test.map(tokenize, batched=True)

# 3. Load pre-trained model with classification head
print("Loading pre-trained DistilBERT model for sequence classification...")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# 4. Training arguments
training_args_dict = {
    "output_dir": "./results",
    "num_train_epochs": 2,
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 8,
    "logging_steps": 50,
    "save_strategy": "epoch"
}

# Compatibility for eval_strategy / evaluation_strategy across transformer versions
try:
    args = TrainingArguments(eval_strategy="epoch", **training_args_dict)
except TypeError:
    args = TrainingArguments(evaluation_strategy="epoch", **training_args_dict)

def compute_metrics(pred):
    preds = np.argmax(pred.predictions, axis=1)
    return {"accuracy": float(accuracy_score(pred.label_ids, preds))}

# 5. Train
print("\nStarting model training...")
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    compute_metrics=compute_metrics
)
trainer.train()

# 6. Evaluate and save
print("\nEvaluating model performance...")
metrics = trainer.evaluate()
print("Evaluation metrics:", metrics)

output_model_dir = "./fine_tuned_distilbert_imdb"
model.save_pretrained(output_model_dir)
tokenizer.save_pretrained(output_model_dir)
print(f"Model successfully saved to {output_model_dir}")
