"""Decklist parsing + legality checks against indexed card data.

Accepts the common export shapes:
    4 Lightning Bolt
    1x Sol Ring
    1 Sol Ring (CMM) 400          <- Arena / Moxfield set + collector number
    Commander / Deck / Sideboard  <- section headers
    SB: 2 Duress
"""
import re
from dataclasses import dataclass, field

LINE_RE = re.compile(r"^(?:(\d+)\s*x?\s+)?(.+?)(?:\s+\([A-Za-z0-9]+\)(?:\s+\S+)?)?\s*(?:\*\w+\*)?$")
HEADERS = {"commander": "commander", "deck": "main", "mainboard": "main", "main": "main",
           "sideboard": "side", "companion": "side", "maybeboard": None, "about": None}

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10}

# Deck construction by format. Comprehensive Rules refs: 100.2a (60-card minimum,
# 4-copy limit, basics exempt), 100.4a (15-card sideboard), 903.5 (Commander:
# exactly 100 incl. commander, singleton, color identity). Verify any format not
# listed here against the current rules / tournament policy.
FORMAT_RULES = {
    "commander": {"size": 100, "exact": True, "copies": 1, "identity": True, "sideboard": 0},
    "brawl": {"size": 100, "exact": True, "copies": 1, "identity": True, "sideboard": 0},
    "_constructed": {"size": 60, "exact": False, "copies": 4, "identity": False, "sideboard": 15},
}


@dataclass
class Entry:
    count: int
    name: str
    zone: str  # commander | main | side


@dataclass
class Issue:
    level: str  # error | warning
    message: str
    rule: str | None = None


@dataclass
class DeckReport:
    fmt: str
    issues: list = field(default_factory=list)
    cards: dict = field(default_factory=dict)  # input name -> card doc

    @property
    def legal(self):
        return not any(i.level == "error" for i in self.issues)

    def render(self):
        head = f"Deck check ({self.fmt}): {'LEGAL' if self.legal else 'NOT LEGAL'}"
        lines = [f"- [{i.level}] {i.message}" + (f" (see {i.rule})" if i.rule else "") for i in self.issues]
        return "\n".join([head] + (lines or ["- no issues found"]))


def parse_decklist(text):
    zone, entries = "main", []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("//", "#")):
            continue
        key = line.rstrip(":").lower()
        if key in HEADERS:
            zone = HEADERS[key]
            continue
        if zone is None:
            continue
        this_zone = zone
        if line.upper().startswith("SB:"):
            this_zone, line = "side", line[3:].strip()
        m = LINE_RE.match(line)
        if m:
            entries.append(Entry(int(m.group(1) or 1), m.group(2).strip(), this_zone))
    return entries


def copy_limit(card, default):
    type_line, text = card.get("type_line", ""), card.get("oracle_text", "")
    if "Basic" in type_line and "Land" in type_line:
        return None
    if re.search(r"A deck can have any number of cards named", text):
        return None
    m = re.search(r"A deck can have up to (\w+) cards named", text)
    if m:
        return WORDS.get(m.group(1).lower(), default)
    return default


def check_deck(entries, fmt, lookup):
    """lookup(name) -> card doc or None (Retriever.lookup_card)."""
    spec = FORMAT_RULES.get(fmt, FORMAT_RULES["_constructed"])
    rep = DeckReport(fmt)
    totals, identity = {}, set()

    for e in entries:
        card = lookup(e.name)
        if card is None:
            rep.issues.append(Issue("error", f"Card not found: '{e.name}'"))
            continue
        if not card.get("_exact", True):
            rep.issues.append(Issue("warning", f"'{e.name}' matched fuzzily to '{card['name']}' — check spelling"))
        rep.cards[e.name] = card
        totals.setdefault(card["name"], [0, card])[0] += e.count if e.zone != "side" else 0
        if e.zone == "commander":
            identity |= set(card.get("color_identity", []))

        if fmt in card.get("banned_formats", []):
            rep.issues.append(Issue("error", f"{card['name']} is banned in {fmt}"))
        elif fmt in card.get("restricted_formats", []):
            if e.count > 1:
                rep.issues.append(Issue("error", f"{card['name']} is restricted in {fmt} (max 1)"))
        elif fmt not in card.get("legal_formats", []) and not fmt.startswith("_"):
            rep.issues.append(Issue("error", f"{card['name']} is not legal in {fmt}"))

    for name, (count, card) in totals.items():
        limit = copy_limit(card, spec["copies"])
        if limit is not None and count > limit:
            rep.issues.append(Issue("error", f"{count} copies of {name} (limit {limit})",
                                    "903.5b" if spec["copies"] == 1 else "100.2a"))

    main = sum(e.count for e in entries if e.zone in ("main", "commander"))
    side = sum(e.count for e in entries if e.zone == "side")
    if spec["exact"] and main != spec["size"]:
        rep.issues.append(Issue("error", f"Deck has {main} cards; {fmt} requires exactly {spec['size']}", "903.5a"))
    elif not spec["exact"] and main < spec["size"]:
        rep.issues.append(Issue("error", f"Deck has {main} cards; minimum is {spec['size']}", "100.2a"))
    if side > spec["sideboard"]:
        rep.issues.append(Issue("error", f"Sideboard has {side} cards; max {spec['sideboard']}", "100.4a"))

    if spec["identity"]:
        if not any(e.zone == "commander" for e in entries):
            rep.issues.append(Issue("error", "No commander given (add a 'Commander' section)", "903.3"))
        else:
            for name, (_, card) in totals.items():
                extra = set(card.get("color_identity", [])) - identity
                if extra:
                    rep.issues.append(Issue("error", f"{name} is outside the commander's color identity "
                                                     f"({''.join(sorted(extra))})", "903.5c"))
    return rep
