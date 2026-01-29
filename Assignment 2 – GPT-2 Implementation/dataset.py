# dataset.py
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken

# Loads the GPT-2 tokenizer
def get_tokenizer(name="gpt2"):
    return tiktoken.get_encoding(name)

"""
-----------------------------------------------------------------------
    Dataset for autoregressive language modeling (next-token prediction).
    Given a raw text string, this dataset:
      1) tokenizes the full text into a 1D tensor of token ids
      2) generates training samples using a sliding window
    Each sample is a pair (x, y):
    x: tokens[i : i + max_length]           shape: (max_length,)
    y: tokens[i + 1 : i + max_length + 1]   shape: (max_length,)
    Intuition:
      y is x shifted by one token, so the model learns to predict
      the next token at each position.
-----------------------------------------------------------------------
"""

class TextTokenDataset(Dataset):
    def __init__(self, text: str, max_length: int, stride: int, tokenizer_name="gpt2"):
        super().__init__()
        enc = get_tokenizer(tokenizer_name)
        self.tokens = torch.tensor(enc.encode(text), dtype=torch.long)

        self.max_length = max_length
        self.stride = stride

        # Number of available samples in the sliding window view
        # Each sample needs (max_length + 1) tokens to build x and y
        # If the text is too short, num_samples becomes 0.
        self.num_samples = max(0, (len(self.tokens) - (max_length + 1)) // stride + 1)
        
   # Total number of (x, y) pairs this dataset can provide
    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        start = idx * self.stride
        end = start + self.max_length + 1 # +1 because we need shifted target tokens
        chunk = self.tokens[start:end]
        x = chunk[:-1].clone()      # Input tokens (context)
        y = chunk[1:].clone()       # Target tokens (next-token labels)
        return x, y


    """
    ---------------------------------------------------------------------------
    Convenience wrapper that builds a TextTokenDataset and returns a DataLoader.
    shuffle = True is typically used for training.
    drop_last = True is often used for training to keep batch shapes consistent.
    For validation, shuffle = False and drop_last = False are common.
    ---------------------------------------------------------------------------
    """
def create_dataloader_v1(text: str, batch_size: int, max_length: int, stride: int,
                         drop_last: bool, shuffle: bool, num_workers: int = 0):
    ds = TextTokenDataset(text=text, max_length=max_length, stride=stride)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)


