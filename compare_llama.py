import math

import torch
from torch.utils.data import Dataset
from transformers import DataCollatorWithPadding, GPT2TokenizerFast, TrainerCallback, set_seed
from transformers import TrainingArguments, Trainer
from transformers.loss.loss_utils import ForCausalLMLoss

from utils import create_hf_llama, create_hf_gptr, plot_loss


MAX_LEN = 1024


class AutoGPTModel:

    MODEL_FACTORY_MAP = {
        "gptr": create_hf_gptr,
        "llama": create_hf_llama,
    }

    @staticmethod
    def from_config(model_type: str, tokenizer_type: str = "gpt-noomo-32k"):
        if model_type not in AutoGPTModel.MODEL_FACTORY_MAP:
            raise ValueError(f"Unknown model_type: {model_type}")

        tokenizer = GPT2TokenizerFast.from_pretrained(f"data/{tokenizer_type}", local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoGPTModel.MODEL_FACTORY_MAP[model_type](tokenizer)
        return model, tokenizer


class TextDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_seq_length=MAX_LEN):
        with open(file_path, "r", encoding="utf-8") as file:
            texts = [line.strip() for line in file if line.strip()]

        self.data_idx = tokenizer(
            texts,
            truncation=True,
            add_special_tokens=False,
            max_length=max_seq_length - 1,
        )["input_ids"]
        self.eos_token_id = tokenizer.eos_token_id
        self.pad = DataCollatorWithPadding(tokenizer)

    def __len__(self):
        return len(self.data_idx)

    def __getitem__(self, idx):
        return {"input_ids": self.data_idx[idx] + [self.eos_token_id]}

    def collate(self, features):
        batch = self.pad(features)
        labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        # Trainer counts every non-ignored label. The first token has no preceding prediction.
        labels[:, 0] = -100
        batch["labels"] = labels
        return batch


class EpochMetrics(TrainerCallback):
    """Track token-weighted training loss for variable-length batches."""

    def __init__(self):
        self.losses = []
        self.total_loss = 0.0
        self.total_tokens = 0

    def compute_loss(self, outputs, labels, num_items_in_batch):
        # Use the same causal shift and accumulation-window denominator for both models.
        loss = ForCausalLMLoss(
            logits=outputs.logits,
            labels=labels,
            vocab_size=outputs.logits.size(-1),
            num_items_in_batch=num_items_in_batch,
        )
        self.total_loss += loss.detach() * num_items_in_batch
        self.total_tokens += labels.ne(-100).sum()
        return loss

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch_loss = (self.total_loss / self.total_tokens).item()
        self.losses.append(epoch_loss)
        print(f"Epoch {state.epoch:.0f}: loss={epoch_loss:.4f}, PPL={math.exp(epoch_loss):.4f}")
        self.total_loss = 0.0
        self.total_tokens = 0


def main():
    torch.set_float32_matmul_precision("high")
    dataset = None
    epoch_losses = {}
    step_losses = {}

    for model_type in ("llama", "gptr"):
        args = TrainingArguments(
            output_dir=f"train_products/compare_llama/{model_type}",
            num_train_epochs=25,
            per_device_train_batch_size=16,
            gradient_accumulation_steps=2,
            learning_rate=1e-4,
            lr_scheduler_type="constant",
            optim="adamw_torch",
            weight_decay=0.0,
            max_grad_norm=0.0,
            seed=42,
            data_seed=42,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
        )
        set_seed(args.seed)
        model, tokenizer = AutoGPTModel.from_config(model_type)
        if dataset is None:
            dataset = TextDataset("data/dataset.txt", tokenizer)

        name = type(model).__name__
        print(f"Training {name} on {len(dataset)} examples")
        metrics = EpochMetrics()
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=dataset,
            data_collator=dataset.collate,
            processing_class=tokenizer,
            compute_loss_func=metrics.compute_loss,
            callbacks=[metrics],
        )
        trainer.train()
        epoch_losses[name] = metrics.losses
        step_losses[name] = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
        del trainer, model

    plot_loss(epoch_losses, x_label="Epochs")
    plot_loss(step_losses)


if __name__ == "__main__":
    main()
