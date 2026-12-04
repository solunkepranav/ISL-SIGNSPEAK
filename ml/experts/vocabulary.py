from __future__ import annotations

import string

ALPHABET_CLASSES: tuple[str, ...] = tuple(string.ascii_uppercase)  # 26: A-Z
NUMBER_CLASSES: tuple[str, ...] = tuple(str(i) for i in range(10))  # 10: 0-9
WORD_CLASSES: tuple[str, ...] = (
    "Hello",
    "Thank you",
    "Sorry",
    "Please",
    "Help",
    "Yes",
    "No",
    "Water",
    "Food",
    "Good",
    "Bad",
    "Name",
    "Friend",
    "Home",
    "Stop",
)  # 15 words
PHRASE_CLASSES: tuple[str, ...] = (
    "How are you?",
    "What is your name?",
    "My name is...",
    "I need help.",
    "Thank you very much.",
    "Where are you going?",
    "I am fine.",
    "Please help me.",
    "Good morning.",
    "See you later.",
)  # 10 phrases

CATEGORY_CLASSES: dict[str, tuple[str, ...]] = {
    "ALPHABET": ALPHABET_CLASSES,
    "NUMBER": NUMBER_CLASSES,
    "WORD": WORD_CLASSES,
    "PHRASE": PHRASE_CLASSES,
}

ALL_CLASSES: tuple[str, ...] = (
    ALPHABET_CLASSES + NUMBER_CLASSES + WORD_CLASSES + PHRASE_CLASSES
)  # 61 classes total
