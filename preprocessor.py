import re
import sys


def clean_text(text: str) -> str:
    """Clean the input text for tokenization.

    - Lowercases the text.
    - Removes punctuation (keeping spaces and alphanumeric).
    - Collapses multiple whitespace into single space.
    - Strips leading/trailing whitespace.
    """
    # lowercase
    text = text.lower()
    # remove non-alphanumeric characters (except spaces)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def process_file(input_path: str, output_path: str) -> None:
    """Read the input file, clean the text, and write to output file."""
    with open(input_path, "r", encoding="utf-8") as infile:
        data = infile.read()

    cleaned = clean_text(data)

    with open(output_path, "w", encoding="utf-8") as outfile:
        outfile.write(cleaned)


if __name__ == "__main__":
    # predefined file names
    input_file = "example_corpus.txt"
    output_file = "cleaned_corpus.txt"
    process_file(input_file, output_file)
    print(f"Cleaned text written to {output_file}")
