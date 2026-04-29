import re
import torch

# Character Set
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
char2idx = {c: i + 1 for i, c in enumerate(CHARS)}
idx2char = {v: k for k, v in char2idx.items()}
num_classes = len(CHARS) + 1  # Index 0 is CTC blank

def encode(text):
    """Encodes a string into a list of character indices."""
    return [char2idx[c] for c in text if c in char2idx]

def decode_ctc(seq):
    """Decodes a CTC output sequence into a readable string."""
    result, prev = [], None
    for idx in seq:
        # Handle both tensor elements and integers
        idx_val = idx.item() if hasattr(idx, 'item') else idx
        if idx_val != prev and idx_val != 0:
            result.append(idx2char.get(idx_val, '?'))
        prev = idx_val
    return ''.join(result)

def clean_label(text):
    """Normalizes and cleans plate labels."""
    if not isinstance(text, str):
        text = str(text)
    text = text.strip().upper()
    return re.sub(r'[^A-Z0-9]', '', text)
