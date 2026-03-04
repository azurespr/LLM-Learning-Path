import sentencepiece as spm
from typing import List
import os

MODEL_PREFIX = "spm_model"
VOCAB_SIZE = 500
MODEL_TYPE = "bpe"


def train_sentencepiece(input_file: str,
                        model_prefix: str = MODEL_PREFIX,
                        vocab_size: int = VOCAB_SIZE,
                        model_type: str = MODEL_TYPE) -> None:
    """Train a SentencePiece model on the given input corpus."""
    # sentencepiece expects a plain text file
    spm.SentencePieceTrainer.train(
        input=input_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=1.0,
    )


def load_model(model_prefix: str = MODEL_PREFIX) -> spm.SentencePieceProcessor:
    """Load a trained SentencePiece model."""
    sp = spm.SentencePieceProcessor()
    sp.load(f"{model_prefix}.model")
    return sp


def encode_text(sp: spm.SentencePieceProcessor, text: str) -> List[str]:
    """Encode text into sentencepiece tokens (ids or pieces)."""
    return sp.encode(text, out_type=str)


def encode_file(input_path: str,
                output_path: str,
                sp: spm.SentencePieceProcessor) -> None:
    """Read text from file, encode and write tokens (one per line)."""
    with open(input_path, "r", encoding="utf-8") as infile:
        data = infile.read()

    pieces = encode_text(sp, data)
    with open(output_path, "w", encoding="utf-8") as outfile:
        outfile.write("\n".join(pieces))


if __name__ == "__main__":
    # fixed paths
    corpus = "cleaned_corpus.txt"
    model_prefix = MODEL_PREFIX

    # train the model if it doesn't exist
    if not os.path.exists(f"{model_prefix}.model"):
        print("Training SentencePiece model...")
        train_sentencepiece(corpus)
        print("Model training complete.")
    else:
        print("SentencePiece model already exists, skipping training.")

    sp = load_model(model_prefix)
    output_file = "tokens.txt"
    encode_file(corpus, output_file, sp)
    print(f"Encoded tokens written to {output_file}")
