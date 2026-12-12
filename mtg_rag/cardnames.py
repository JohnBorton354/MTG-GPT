"""Card name parsing: the short/'called' name, and self-reference masking for training text.

Pure functions (no Elasticsearch) so they're easy to unit test, same spirit as hints.py.
"""
import re

MIN_VARIANT_LEN = 3


def name_variants(name):
    """Full card name -> [front face name, short/'called' name, ...], longest first.

    'Narset, Enlightened Master' -> ['Narset, Enlightened Master', 'Narset']
    "Jace, Vryn's Prodigy // Jace, Telepath Unbound" -> ["Jace, Vryn's Prodigy", 'Jace']
    'Sol Ring' -> ['Sol Ring']
    """
    front = name.split(" // ")[0].strip()
    variants = {front}  # the front-face name is always kept, however short
    if "," in front:
        short = front.split(",")[0].strip()
        if len(short) >= MIN_VARIANT_LEN:
            variants.add(short)
    return sorted(variants, key=len, reverse=True)


def anonymize_self_references(name, text, token="{self}"):
    """Replace this card's own name (and its short-name variant) with `token` wherever it
    appears in `text`. Longest variant first, so the full name is masked before a short-name
    variant could match part of it."""
    for variant in name_variants(name):
        pattern = r"(?<![\w-])" + re.escape(variant) + r"(?![\w-])"
        text = re.sub(pattern, token, text)
    return text
