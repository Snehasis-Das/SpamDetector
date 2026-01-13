import re


_NUM_TOKEN = "<num>"


def clean_text(text: str) -> str:
    """
    Clean raw SMS/email text for vectorization.

    Steps:
    1. Lowercase
    2. Normalize numbers
    3. Remove punctuation
    4. Normalize whitespace

    Parameters
    ----------
    text : str
        Raw input text.

    Returns
    -------
    str
        Cleaned text.
    """
    if not isinstance(text, str):
        raise TypeError("Input text must be a string")

    # Lowercase
    text = text.lower()

    # Normalize numbers (e.g. 1000, 21st, ₹500 → <num>)
    text = re.sub(r"\d+", _NUM_TOKEN, text)

    # Remove punctuation (keep words and <num>)
    text = re.sub(r"[^\w\s<>]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
