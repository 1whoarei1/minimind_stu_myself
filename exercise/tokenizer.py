# A tiny character-level tokenizer for our MiniMind study project.


def build_vocab(texts):
    """Build one shared mapping from characters to integer IDs."""
    vocab = {"<unk>": 0}

    for text in texts:
        for char in text:
            if char not in vocab:
                vocab[char] = len(vocab)

    return vocab


def encode(text, vocab):
    """Convert text into token IDs using an existing vocabulary."""
    unk_id = vocab["<unk>"]
    token_ids = []

    for char in text:
        token_id = vocab.get(char, unk_id)
        token_ids.append(token_id)

    return token_ids


def decode(token_ids, vocab):
    """Convert token IDs back into text."""
    id_to_char = {}

    for char, token_id in vocab.items():
        id_to_char[token_id] = char

    decoded_chars = []
    for token_id in token_ids:
        char = id_to_char.get(token_id, "<unk>")
        decoded_chars.append(char)

    return "".join(decoded_chars)
