"""
------------------------------------------------------------
This script runs a GPT-2 model that was fine-tuned using an
Instruction → Response format and allows interactive use
from the command line.

It loads the saved checkpoint of the trained model, creates
a matching tokenizer, and switches the model to evaluation
mode so it is used only for text generation and not for
further training.

On each iteration, the user types an instruction and
optionally an additional input. The text is formatted in
exactly the same way it was during training, converted into
token IDs, and passed to the generation function with
controlled sampling (temperature and top-k).

The generated tokens are decoded back into readable text.
Only the newly produced part after the prompt is printed,
and the output is trimmed if the model starts generating
new section headers such as “### Instruction” or “### Input”.

This file is intended for inference and demonstration
purposes only, not for training the model.
---------------------------------------------------------
"""
import torch
import tiktoken

from previous_chapters import (
    GPTModel,
    generate,
    text_to_token_ids,
    token_ids_to_text
)

# Must match the finetuned model config
GPT_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,
    "emb_dim": 768,
    "n_layers": 12,
    "n_heads": 12,
}

# Path to the saved instruction-finetuned checkpoint
MODEL_PATH = "gpt2small124M-sft.pth"


def format_prompt(instruction: str, user_input: str = "") -> str:
    """
    Match the instruction-tuning format:
    - If input is provided: include ### Input section.
    - Otherwise: omit it (many datasets allow empty input).
    """
    instruction = instruction.strip()
    user_input = (user_input or "").strip()

    header = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
    )

    if user_input:
        return (
            f"{header}"
            f"\n\n### Instruction:\n{instruction}"
            f"\n\n### Input:\n{user_input}"
            f"\n\n### Response:\n"
        )
    else:
        return (
            f"{header}"
            f"\n\n### Instruction:\n{instruction}"
            f"\n\n### Response:\n"
        )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tok = tiktoken.get_encoding("gpt2")

    model = GPTModel(GPT_CONFIG)
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    print("Loaded finetuned model:", MODEL_PATH)
    print("Type 'exit' to quit.\n")

    while True:
        instruction = input("Instruction> ").strip()
        if instruction.lower() in {"exit", "quit"}:
            break
        if not instruction:
            continue

        user_input = input("Input (optional)> ").strip()

        # Format prompt in the same way as during training
        prompt = format_prompt(instruction, user_input)

        idx = text_to_token_ids(prompt, tok).to(device)

        out_ids = generate(
            model=model,
            idx=idx,
            max_new_tokens=200,
            context_size=GPT_CONFIG["context_length"],
            eos_id=50256,
            temperature=0.8,
            top_k=50,
        )

        full_text = token_ids_to_text(out_ids, tok)

        # Take only the new tokens after the prompt
        response = full_text[len(prompt):].strip()

        # Optional: stop printing if the model starts a new section header
        # (helps avoid it continuing with "### Instruction:" etc.)
        for stop_tag in ["\n### Instruction:", "\n### Input:", "\n### Response:"]:
            if stop_tag in response:
                response = response.split(stop_tag, 1)[0].strip()

        print("\n--- Model response ---")
        print(response)
        print("----------------------\n")


if __name__ == "__main__":
    main()


