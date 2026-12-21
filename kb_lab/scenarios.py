"""English and Arabic questions for the fictional paper-craft demo corpus."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    en: str
    ar: str
    primary: tuple[str, str]
    supplemental: tuple[str, str] | None
    review: str


SCENARIOS = (
    Scenario(
        "paper-plane", "Fold a paper airplane",
        "How do I fold matching wings on a paper airplane?",
        "كيف أطوي جناحين متماثلين لطائرة ورقية؟",
        ("demo.paper-plane", "Folding the wings"), None,
        "The evidence should explain using the center fold as a guide and matching the wing edges.",
    ),
    Scenario(
        "corner-bookmark", "Fit a corner bookmark",
        "How does a folded corner bookmark fit over a book page?",
        "كيف أضع إشارة مرجعية ورقية مطوية فوق زاوية صفحة الكتاب؟",
        ("demo.corner-bookmark", "Fitting the bookmark"), None,
        "The evidence should describe sliding the pocket over a single page corner.",
    ),
    Scenario(
        "paper-square", "Make a paper square",
        "How can I make a square from a rectangular sheet of paper, and what is a diagonal fold?",
        "كيف أحوّل ورقة مستطيلة إلى مربع، وما معنى الطي القطري؟",
        ("demo.paper-shapes", "Making a square"), ("demo.glossary", "Diagonal fold"),
        "Look for the square-making steps and the glossary entry on diagonal folds.",
    ),
)
