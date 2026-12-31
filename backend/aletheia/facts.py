"""Cross-file facts. Compares details pulled from different files and states only what matches or differs."""
from collections import defaultdict

LINKED = {"iban": "Bank account", "phone": "Phone number", "email": "Email address", "link": "Link", "reference": "Reference number", "amount": "Amount"}


def compare(sources: list[dict]) -> list[dict]:
    """sources: [{evidence, run, entities}] from the newest completed run of each text-bearing check."""
    seen: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    amounts: dict[str, dict[str, dict]] = defaultdict(dict)
    for source in sources:
        for entity in source["entities"]:
            if entity["type"] not in LINKED:
                continue
            citation = {"evidence": source["evidence"], "run": source["run"], "ref": entity["ref"], "text": entity["text"]}
            seen[entity["type"], entity["value"]].setdefault(source["evidence"], citation)
            if entity["type"] == "amount":
                amounts[source["evidence"]].setdefault(entity["value"], citation)

    facts = []
    for (kind, value), places in seen.items():
        if len(places) > 1:
            names = ", ".join(places)
            facts.append({"type": "match", "title": f"{LINKED[kind]} {value} appears in {len(places)} files", "detail": f"Found in {names}.", "citations": list(places.values())})
    single: dict[str, list[dict]] = defaultdict(list)
    for file in sorted(amounts):
        if len(amounts[file]) == 1:
            value, citation = next(iter(amounts[file].items()))
            single[value].append(citation)
    if len(single) > 1:
        said = [f"{' and '.join(c['evidence'] for c in places)} {'say' if len(places) > 1 else 'says'} {value}" for value, places in single.items()]
        facts.append({"type": "difference", "title": ", ".join(said), "detail": "The files mention different amounts. This may matter or may refer to different payments.",
                      "citations": [c for places in single.values() for c in places]})
    for source in sources:
        for entity in source["entities"]:
            if entity["type"] == "iban" and entity["valid"] is False:
                facts.append({"type": "difference", "title": f"Account number in {source['evidence']} fails its checksum", "detail": "It was misread, mistyped or is not a real account number.",
                              "citations": [{"evidence": source["evidence"], "run": source["run"], "ref": entity["ref"], "text": entity["text"]}]})
    return sorted(facts, key=lambda f: f["type"] != "difference")


def duplicates(evidence: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for item in evidence:
        groups[item["sha256"]].append(item["label"])
    return [{"type": "match", "title": f"{', '.join(labels)} are the same file", "detail": "Their hashes are identical.", "citations": []} for labels in groups.values() if len(labels) > 1]
