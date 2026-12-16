"""Same preprocessing as the training notebooks."""
import re


def clean_tokens(text: str) -> list[str]:
    text = text.replace("’", "'").replace("‘", "'")
    return re.findall(r"(?:[a-z]\.){2,}|[a-z0-9]+(?:[-'][a-z0-9]+)*", text)


def preprocess(text: str) -> str:
    text = " ".join(text.split()).lower()
    return " ".join(clean_tokens(text))