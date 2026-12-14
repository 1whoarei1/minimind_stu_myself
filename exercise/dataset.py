# Build next-token training pairs from one token sequence.


def build_sample(token_ids):
    """Return input IDs and the next-token targets."""
    if len(token_ids) < 2:
        raise ValueError("A training sequence needs at least two tokens.")

    input_ids = token_ids[:-1]
    target_ids = token_ids[1:]

    return input_ids, target_ids
