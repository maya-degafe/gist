"""Curated topics.

Random Wikipedia articles are mostly villages and beetles, so v0 uses a
hand-picked list of explainable concepts. Each title must match a Wikipedia
article. Add your own; tests check the list has no duplicates.
"""

import random

TOPICS: dict[str, list[str]] = {
    "economics": [
        "Opportunity cost", "Inflation", "Comparative advantage", "Moral hazard",
        "Tragedy of the commons", "Network effect", "Price elasticity of demand",
    ],
    "science": [
        "CRISPR", "Placebo", "Plate tectonics", "Entropy", "Antibiotic resistance",
        "Photosynthesis", "Herd immunity", "Black hole",
    ],
    "technology": [
        "Public-key cryptography", "Large language model", "Blockchain",
        "Content delivery network", "Two-phase commit protocol", "Garbage collection (computer science)",
        "Differential privacy",
    ],
    "psychology": [
        "Confirmation bias", "Dunning–Kruger effect", "Cognitive dissonance",
        "Anchoring effect", "Spacing effect", "Bystander effect",
    ],
    "history & society": [
        "Marshall Plan", "Printing press", "Electoral College (United States)",
        "Green Revolution", "Bretton Woods system", "Universal basic income",
    ],
}


def all_topics() -> list[tuple[str, str]]:
    return [(cat, t) for cat, titles in TOPICS.items() for t in titles]


def pick_topic(category: str | None = None, rng: random.Random | None = None) -> tuple[str, str]:
    rng = rng or random.Random()
    if category:
        if category not in TOPICS:
            raise KeyError(category)
        return category, rng.choice(TOPICS[category])
    return rng.choice(all_topics())