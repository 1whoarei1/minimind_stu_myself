from pathlib import Path

import torch

from model import TinyModel
from tokenizer import encode, decode


def generate(model, prompt, vocab, max_new_tokens=8):
    """Greedily generate tokens one at a time from a prompt."""
    generated_ids = encode(prompt, vocab)
    trace = []

    for step in range(max_new_tokens):
        # The model receives the prompt plus all tokens generated so far.
        X = torch.tensor([generated_ids], dtype=torch.long)

        # Run the model and inspect the final input position.
        logits = model(X)
        next_token_logits = logits[0, -1, :]

        # Greedy decoding: choose the token with the highest logit.
        next_token_id = int(torch.argmax(next_token_logits).item())
        next_token = decode([next_token_id], vocab)

        # Save a small trace so we can inspect every generation step.
        trace.append({
            "step": step + 1,
            "input_ids": generated_ids.copy(),
            "logits_shape": tuple(logits.shape),
            "next_token_id": next_token_id,
            "next_token": next_token,
        })

        # Append the predicted token. It becomes part of the next input.
        generated_ids.append(next_token_id)

        # In this tiny character-level demo, the Chinese full stop is our stop token.
        if next_token_id == vocab.get("。"):
            break

    return decode(generated_ids, vocab), trace


# 1. Find the checkpoint file beside this script.
checkpoint_path = Path(__file__).with_name("tiny_model_checkpoint.pt")

# 2. Read the saved data from disk.
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
)

# 3. Recover the vocabulary and model configuration.
vocab = checkpoint["vocab"]
hidden_size = checkpoint["hidden_size"]
vocab_size = len(vocab)

# 4. Recreate the model structure.
model = TinyModel(
    vocab_size=vocab_size,
    hidden_size=hidden_size,
)

# 5. Put the saved parameter values into the new model.
model.load_state_dict(checkpoint["model_state_dict"])

# 6. Switch to evaluation mode.
model.eval()

# 7. Start generation from a prompt.
prompt = "今天天气很"

# inference_mode disables gradient tracking because we are only using the model.
with torch.inference_mode():
    generated_text, trace = generate(
        model=model,
        prompt=prompt,
        vocab=vocab,
        max_new_tokens=8,
    )

print("Checkpoint loaded from:", checkpoint_path)
print("Prompt:", prompt)
print("\n--- Generation steps ---")

for item in trace:
    print(f"Step {item['step']}:")
    print("  Input IDs:", item["input_ids"])
    print("  Logits shape:", item["logits_shape"])
    print("  Chosen token ID:", item["next_token_id"])
    print("  Chosen token:", item["next_token"])

print("\nGenerated text:", generated_text)
