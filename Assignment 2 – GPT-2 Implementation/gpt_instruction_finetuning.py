# gpt_instruction_finetuning.py
"""
Inference script for an instruction-tuned GPT-2 model.

This file loads a fine-tuned GPT-2–style language model and allows
interactive querying from the command line.

Main responsibilities:
----------------------
1. Recreate the exact GPT architecture used during fine-tuning.
2. Load a saved checkpoint containing supervised fine-tuned weights.
3. Format user inputs using an instruction-response template.
4. Convert text to token IDs with the GPT-2 tokenizer.
5. Generate model outputs using controlled sampling
  (temperature + top-k).
6. Decode generated tokens back into readable text.
7. Run in a continuous loop until the user exits.
The model expects prompts in the following format:
Instruction:
<user instruction>
Response:
<generated answer>
This script is intended for evaluation and demonstration of the
fine-tuned model, not for training.
"""
from functools import partial
from importlib.metadata import version
import argparse
import json
import os
import re
import time

import matplotlib.pyplot as plt
import requests
import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Local files
from gpt_download import download_and_load_gpt2
from previous_chapters import (
    calc_loss_loader,
    generate,
    GPTModel,
    load_weights_into_gpt,
    text_to_token_ids,
    train_model_simple,
    token_ids_to_text
)


# Dataset

class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []

        for entry in data:
            prompt = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = prompt + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def format_input(entry):
    instruction_text = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry.get("input") else ""
    return instruction_text + input_text


# Collate

def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=512,
    device="cpu"
):
    # Find the longest (+1 for EOT) in the batch
    batch_max_length = max(len(item) + 1 for item in batch)
    batch_max_length = min(batch_max_length, allowed_max_length)

    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy() + [pad_token_id]  # add EOT

        # truncate BEFORE padding
        new_item = new_item[:batch_max_length]

        # pad to batch_max_length
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))

        inputs = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)

        # ignore all padding targets except first pad (keeps one loss position stable)
        mask = targets == pad_token_id
        idxs = torch.nonzero(mask).squeeze()
        if idxs.numel() > 1:
            targets[idxs[1:]] = ignore_index

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor

# Utils

def download_and_load_json(file_path, url):
    if not os.path.exists(file_path):
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(r.text)

    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, out_path="loss-plot.pdf"):
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    plt.savefig(out_path)
    print(f"Saved plot to {out_path}")



# Main
def main(test_mode=False):
    # Versions (nice for report/video)
    print("Package versions:")
    for p in ["matplotlib", "tiktoken", "torch", "tqdm", "tensorflow"]:
        print(f"  {p}: {version(p)}")
    print("-" * 60)

    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("-" * 60)


    # Load instruction dataset
    file_path = "instruction-data.json"
    url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
    data = download_and_load_json(file_path, url)

    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.10)

    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]

    if test_mode:
        train_data = train_data[:10]
        val_data = val_data[:10]
        test_data = test_data[:10]

    print("Training set length:", len(train_data))
    print("Validation set length:", len(val_data))
    print("Test set length:", len(test_data))
    print("-" * 60)

    tokenizer = tiktoken.get_encoding("gpt2")


    # DataLoaders
    batch_size = 4
    num_workers = 0
    allowed_max_length = 512 if not test_mode else 120

    collate = partial(custom_collate_fn, device=device, allowed_max_length=allowed_max_length)

    train_loader = DataLoader(
        InstructionDataset(train_data, tokenizer),
        batch_size=batch_size,
        collate_fn=collate,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers
    )
    val_loader = DataLoader(
        InstructionDataset(val_data, tokenizer),
        batch_size=batch_size,
        collate_fn=collate,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers
    )

    # Load pretrained GPT-2 small (124M) from OpenAI checkpoint
   
    BASE_CONFIG = {
        "vocab_size": 50257,
        "context_length": 1024,  # model side is 1024; we truncate batches to 512 for speed
        "drop_rate": 0.0,
        "qkv_bias": True,
        "emb_dim": 768,
        "n_layers": 12,
        "n_heads": 12,
    }

    model_size = "124M"
    print("Downloading/loading GPT-2 weights (OpenAI):", model_size)
    _, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")

    model = GPTModel(BASE_CONFIG)
    load_weights_into_gpt(model, params)
    model.to(device)
    model.eval()
    print("Loaded model: gpt2-small (124M)")
    print("-" * 60)


    # Initial losses
    with torch.no_grad():
        init_train_loss = calc_loss_loader(train_loader, model, device, num_batches=2 if test_mode else 5)
        init_val_loss = calc_loss_loader(val_loader, model, device, num_batches=2 if test_mode else 5)
    print("Initial train loss:", init_train_loss)
    print("Initial val loss:", init_val_loss)
    print("-" * 60)


    # Finetune
    lr = 5e-5
    weight_decay = 0.1
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    num_epochs = 2  
    eval_freq = 20
    eval_iter = 50

    start_time = time.time()
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=eval_freq, eval_iter=eval_iter,
        start_context=format_input(val_data[0]), tokenizer=tokenizer
    )
    minutes = (time.time() - start_time) / 60
    print(f"Finetuning completed in {minutes:.2f} minutes.")
    print("-" * 60)

    # Plot losses
    if len(train_losses) > 0:
        epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
        plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, out_path="loss-plot.pdf")


    # Generate on test set + save results
    print("Generating responses on test set...")
    for i, entry in tqdm(enumerate(test_data), total=len(test_data)):
        input_text = format_input(entry)

        token_ids = generate(
            model=model,
            idx=text_to_token_ids(input_text, tokenizer).to(device),
            max_new_tokens=128,
            context_size=BASE_CONFIG["context_length"],
            eos_id=50256
        )

        generated_text = token_ids_to_text(token_ids, tokenizer)
        response_text = generated_text[len(input_text):].replace("### Response:", "").strip()
        test_data[i]["model_response"] = response_text

    out_json = "instruction-data-with-response.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)
    print(f"Saved responses to {out_json}")

    # Save model
    model_name = "gpt2small124M-sft.pth"
    torch.save(model.state_dict(), model_name)
    print(f"Saved finetuned model to {model_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Instruction finetuning for GPT-2 small (124M)")
    parser.add_argument("--test_mode", action="store_true", help="Run on a tiny subset for quick test.")
    args = parser.parse_args()
    main(test_mode=args.test_mode)
