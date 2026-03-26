# nlp_analyzer.py

import nltk
from nltk.tokenize import word_tokenize

# words indicating internal causes (person blamed)
internal_causes = [
    "memory", "ability", "age", "skill",
    "intelligence", "rigid", "decline"
]

# words indicating external causes (system blamed)
external_causes = [
    "system", "software", "training",
    "environment", "complexity", "interface"
]


def attribution_score(text):
    tokens = word_tokenize(text.lower())

    internal_score = sum(word in tokens for word in internal_causes)
    external_score = sum(word in tokens for word in external_causes)

    return internal_score - external_score


def analyze_reasoning(text):

    score = attribution_score(text)

    if score > 0:
        return "Internal Attribution (Person Blamed)"
    elif score < 0:
        return "External Attribution (Situation Blamed)"
    else:
        return "Neutral Reasoning"