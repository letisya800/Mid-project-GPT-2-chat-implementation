# train.py
"""
------------------------------------------------------------------
Training script for a GPT-2 style language model (next-token prediction).
1) Downloads/loads the training text ("the-verdict.txt")
2) Builds train/validation DataLoaders that return (x, y) token batches
3) Initializes the GPT model and optimizer (AdamW)
4) Runs a short training loop with periodic evaluation
5) (Optional) Generates a small text sample after each epoch
6) Saves a loss plot (loss.pdf) and model weights (model.pth)
Input:
- Raw text corpus
Output:
- Trained model checkpoint: model.pth
- Loss plot: loss.pdf
------------------------------------------------------------------
"""

import os
import requests
import torch
import tiktoken
import matplotlib.pyplot as plt

from model import GPTModel
from dataset import create_dataloader_v1

#  Convert a text string to a tensor of token IDs with shape (1, T)
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    return torch.tensor(encoded, dtype=torch.long).unsqueeze(0)

# Convert token IDs (shape (1, T) or (T,))
# back to a decoded text string
def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


#  Repeatedly predict the next token using argmax on the last position logits
#  Keeps only the last context_size tokens as context
@torch.no_grad()
def generate_text_simple(model, idx, max_new_tokens, context_size):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx

# Compute cross-entropy loss for one batch
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss

#  Average loss over a DataLoader for up to num_batches batches
# Useful for quick evaluation without iterating over the entire dataset
def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (x, y) in enumerate(data_loader):
        if i >= num_batches:
            break
        loss = calc_loss_batch(x, y, model, device)
        total_loss += loss.item()

    return total_loss / num_batches

#  Compute quick train/validation loss 
def evaluate_model(model, train_loader, val_loader, device, eval_iter=1):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss

#  Generate and print a short sample text from the current model,
# to get an intuitive feel for model behavior during training
def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(model, encoded, max_new_tokens=50, context_size=context_size)
        decoded_text = token_ids_to_text(token_ids, tokenizer)
        print(decoded_text.replace("\n", " "))
    model.train()

#  Minimal training loop
def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq=5, eval_iter=1, start_context="Every effort moves you", tokenizer=None):

    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(x, y, model, device)
            loss.backward()
            optimizer.step()

            tokens_seen += x.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter=eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

       # generate a small sample at the end of each epoch
        if tokenizer is not None:
            generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen

# Plot training/validation loss as a function of epochs and tokens seen
 # Saves the plot to a PDF file
def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, out_path="loss.pdf"):
    fig, ax1 = plt.subplots()
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)  # invisible alignment plot
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    plt.savefig(out_path)

"""
    Entry point:
    - loads corpus
    - creates loaders
    - trains model
    - saves plot and model weights
"""
def main():
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Download the-verdict if needed
    file_path = "the-verdict.txt"
    url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"
    if not os.path.exists(file_path):
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        text_data = r.text
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text_data)
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            text_data = f.read()

    # Config like Raschka training script 
    GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 256,  # shortened for faster training
        "emb_dim": 768,
        "n_heads": 12,
        "n_layers": 12,
        "drop_rate": 0.1,
        "qkv_bias": False
    }

    OTHER_SETTINGS = {
        "learning_rate": 5e-4,
        "num_epochs": 1,     
        "batch_size": 2,
        "weight_decay": 0.1
    }

    # model + optimizer
    model = GPTModel(GPT_CONFIG_124M).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=OTHER_SETTINGS["learning_rate"],
                                  weight_decay=OTHER_SETTINGS["weight_decay"])

    # loaders
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))

    train_loader = create_dataloader_v1(
        text_data[:split_idx],
        batch_size=OTHER_SETTINGS["batch_size"],
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader_v1(
        text_data[split_idx:],
        batch_size=OTHER_SETTINGS["batch_size"],
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    tokenizer = tiktoken.get_encoding("gpt2")

    # train
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=OTHER_SETTINGS["num_epochs"],
        eval_freq=5, eval_iter=1,
        start_context="Every effort moves you",
        tokenizer=tokenizer
    )

    # plot + save
    epochs_tensor = torch.linspace(0, OTHER_SETTINGS["num_epochs"], len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, out_path="loss.pdf")

    torch.save(model.state_dict(), "model.pth")
    print("Saved model to model.pth and plot to loss.pdf")


if __name__ == "__main__":
    main()
