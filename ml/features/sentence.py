from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SentenceBuilder:
    """Combines recognized letters, numbers, words, and phrases into readable text."""

    tokens: list[str] = field(default_factory=list)
    _letter_buffer: list[str] = field(default_factory=list)
    _last_emitted: tuple[str, str] | None = None

    def add_prediction(self, category: str, label: str, dedupe_consecutive: bool = True) -> str:
        """Append an accepted prediction; coalesce consecutive letters into words."""
        if dedupe_consecutive and self._last_emitted == (category, label):
            return self.text
        self._last_emitted = (category, label)

        if category in ("ALPHABET", "NUMBER"):
            self._letter_buffer.append(label)
        else:
            self._flush_letters()
            self.tokens.append(label)
        return self.text

    def _flush_letters(self) -> None:
        if self._letter_buffer:
            self.tokens.append("".join(self._letter_buffer))
            self._letter_buffer.clear()

    def space(self) -> str:
        """Explicitly commit current fingerspelled letters as a word boundary."""
        self._flush_letters()
        self._last_emitted = None
        return self.text

    def reset(self) -> None:
        """Clear accumulated tokens and letter buffer."""
        self.tokens.clear()
        self._letter_buffer.clear()
        self._last_emitted = None

    @property
    def text(self) -> str:
        parts = list(self.tokens)
        if self._letter_buffer:
            parts.append("".join(self._letter_buffer))
        return " ".join(parts)
