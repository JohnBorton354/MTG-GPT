"""Parse the official Comprehensive Rules .txt into rule and glossary records.

Download the TXT from https://magic.wizards.com/en/rules (the file name changes
with each set release, e.g. MagicCompRules 20260619.txt).
"""
import re
from pathlib import Path

RULE_RE = re.compile(r"^(\d{3})\.(\d+)([a-z]?)\.?\s+(.+)$")   # 702.19. / 702.19b
SECTION_RE = re.compile(r"^(\d{3})\.\s+(.+)$")                 # 702. Keyword Abilities
CHAPTER_RE = re.compile(r"^([1-9])\.\s+(.+)$")                 # 7. Additional Rules
RULE_REF_RE = re.compile(r"\b(\d{3}\.\d+[a-z]?)\b")
EFFECTIVE_RE = re.compile(r"effective as of (.+?)\.", re.I)


def load_text(path):
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse(text):
    lines = [l.strip() for l in text.split("\n")]

    # The table of contents repeats every chapter/heading, so the body starts at
    # the *second* "1. ..." chapter line, and the glossary/credits at the *last*
    # "Glossary"/"Credits" line.
    chapter_one = [i for i, l in enumerate(lines) if l.startswith("1. ") and CHAPTER_RE.match(l)]
    start = chapter_one[1] if len(chapter_one) > 1 else (chapter_one[0] if chapter_one else 0)
    gloss = [i for i, l in enumerate(lines) if l == "Glossary"]
    g_start = gloss[-1] if gloss and gloss[-1] > start else len(lines)
    credits = [i for i, l in enumerate(lines) if l == "Credits"]
    g_end = credits[-1] if credits and credits[-1] > g_start else len(lines)

    m = EFFECTIVE_RE.search(text)
    effective = m.group(1).strip() if m else None

    rules = _parse_rules(lines[start:g_start])
    glossary = _parse_glossary(lines[g_start + 1 : g_end])
    for rec in rules + glossary:
        rec["effective_date"] = effective
    return rules, glossary


def _parse_rules(lines):
    chapter = section = None
    rules, cur = [], None
    for line in lines:
        if not line:
            continue
        m = RULE_RE.match(line)
        if m:
            sec, num, letter, body = m.groups()
            cur = {
                "kind": "rule",
                "rule_id": f"{sec}.{num}{letter}",
                "parent_id": f"{sec}.{num}" if letter else None,
                "section_id": sec,
                "section": section,
                "chapter": chapter,
                "text": body,
                "examples": [],
            }
            rules.append(cur)
            continue
        m = SECTION_RE.match(line)
        if m:
            section, cur = f"{m.group(1)}. {m.group(2)}", None
            continue
        m = CHAPTER_RE.match(line)
        if m:
            chapter, cur = f"{m.group(1)}. {m.group(2)}", None
            continue
        if cur is None:
            continue
        if line.startswith("Example:"):
            cur["examples"].append(line[len("Example:"):].strip())
        elif cur["examples"]:
            cur["examples"][-1] += " " + line
        else:
            cur["text"] += " " + line

    # Top-level rules whose whole text is a short name ("702.19. Trample") become
    # titles, inherited by their subrules. This is what makes keyword lookups precise.
    titles = {}
    for r in rules:
        if r["parent_id"] is None and len(r["text"]) <= 60 and not r["text"].endswith("."):
            titles[r["rule_id"]] = r["text"]
    for r in rules:
        r["title"] = titles.get(r["parent_id"] or r["rule_id"])
    return rules


def _parse_glossary(lines):
    entries, block = [], []
    for line in lines + [""]:
        if line:
            block.append(line)
        elif block:
            term, definition = block[0], " ".join(block[1:])
            if definition:
                entries.append(
                    {
                        "kind": "glossary",
                        "title": term,
                        "text": definition,
                        "see_rules": sorted(set(RULE_REF_RE.findall(definition))),
                    }
                )
            block = []
    return entries


def embedding_text(rec):
    """What gets embedded: enough context that a lone subrule still makes sense."""
    if rec["kind"] == "glossary":
        return f"Glossary: {rec['title']}. {rec['text']}"
    head = " | ".join(x for x in (rec.get("section"), rec.get("title")) if x)
    ex = (" Example: " + " ".join(rec["examples"])) if rec.get("examples") else ""
    return f"{head} | {rec['rule_id']}: {rec['text']}{ex}"
