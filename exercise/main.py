import torch
from torch import nn
from pathlib import Path

from sample_data import get_samples
from tokenizer import build_vocab, encode, decode
from dataset import build_sample
from model import TinyModel


# 1. Read the raw records and collect all texts.
samples = get_samples()
texts = []
for sample in samples:
    texts.append(sample["text"])

# 2. Build one shared vocabulary for every text.
vocab = build_vocab(texts)
vocab_size = len(vocab)

print("Vocabulary size:", vocab_size)
print("Texts:", texts)

# 3. Convert every text into one training pair (X, Y).
# Each text has its own length, so for now we train on one sequence at a time.
training_examples = []

for text in texts:
    token_ids = encode(text, vocab)
    input_ids, target_ids = build_sample(token_ids)

    X = torch.tensor([input_ids], dtype=torch.long)
    Y = torch.tensor([target_ids], dtype=torch.long)

    training_examples.append((X, Y))

    print("\nText:", text)
    print("Token IDs:", token_ids)
    print("X shape:", tuple(X.shape))
    print("Y shape:", tuple(Y.shape))

# 4. Create one model shared by all training examples.
torch.manual_seed(42)
hidden_size = 16
model = TinyModel(vocab_size=vocab_size, hidden_size=hidden_size)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)


def calculate_loss(model, X, Y):
    """Run a forward pass and calculate the average next-token loss."""
    logits = model(X)

    batch_size, sequence_length, vocab_size_from_logits = logits.shape
    flat_logits = logits.reshape(batch_size * sequence_length, vocab_size_from_logits)
    flat_targets = Y.reshape(batch_size * sequence_length)

    loss = loss_fn(flat_logits, flat_targets)
    return loss


# 5. Measure the average loss before training.
total_loss = 0.0

with torch.no_grad():
    for X, Y in training_examples:
        loss = calculate_loss(model, X, Y)
        total_loss += loss.item()

initial_average_loss = total_loss / len(training_examples)
print("\nInitial average loss:", initial_average_loss)

# 6. Train repeatedly.
epochs = 50

for epoch in range(epochs):
    total_loss = 0.0

    # One iteration processes one training example (one sequence).
    for X, Y in training_examples:
        optimizer.zero_grad()

        loss = calculate_loss(model, X, Y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(training_examples)

    if epoch == 0 or (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch + 1:02d}/{epochs}, average loss: {average_loss:.4f}")

# 7. Measure the average loss after all epochs.
total_loss = 0.0

with torch.no_grad():
    for X, Y in training_examples:
        loss = calculate_loss(model, X, Y)
        total_loss += loss.item()

final_average_loss = total_loss / len(training_examples)

print("\nFinal average loss:", final_average_loss)
print("Loss decreased:", final_average_loss < initial_average_loss)

# 8. Save the trained model so another program can reuse it.
# state_dict() contains the learned tensors, not the Python model class.
checkpoint_path = Path(__file__).with_name("tiny_model_checkpoint.pt")

checkpoint = {
    "model_state_dict": model.state_dict(),
    "vocab": vocab,
    "hidden_size": hidden_size,
}

torch.save(checkpoint, checkpoint_path)
print("\nCheckpoint saved to:", checkpoint_path)

# Show the names and shapes of the saved model parameters.
print("Saved parameter tensors:")
for name, tensor in checkpoint["model_state_dict"].items():
    print(name, tuple(tensor.shape))

# 9. Create a completely new model object with the same architecture.
loaded_checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
)

loaded_vocab = loaded_checkpoint["vocab"]
loaded_hidden_size = loaded_checkpoint["hidden_size"]

loaded_model = TinyModel(
    vocab_size=len(loaded_vocab),
    hidden_size=loaded_hidden_size,
)

# Copy the saved parameter values into the new model object.
loaded_model.load_state_dict(loaded_checkpoint["model_state_dict"])

# eval() switches the model to evaluation mode.
model.eval()
loaded_model.eval()

# Rebuild the input using the vocabulary that was saved with the checkpoint.
loaded_token_ids = encode(texts[0], loaded_vocab)
loaded_input_ids, _ = build_sample(loaded_token_ids)
loaded_X = torch.tensor([loaded_input_ids], dtype=torch.long)

# Compare the original trained model and the newly loaded model.
with torch.inference_mode():
    original_logits = model(loaded_X)
    loaded_logits = loaded_model(loaded_X)

same_output = torch.allclose(original_logits, loaded_logits)
max_difference = (original_logits - loaded_logits).abs().max().item()

print("\n--- Save and load verification ---")
print("Loaded vocabulary matches:", loaded_vocab == vocab)
print("Original output shape:", tuple(original_logits.shape))
print("Loaded output shape:", tuple(loaded_logits.shape))
print("Outputs are equal:", same_output)
print("Maximum output difference:", max_difference)

# 10. Count the model's trainable parameters.
parameter_count = sum(parameter.numel() for parameter in model.parameters())
print("Trainable parameter count:", parameter_count)
