"""Feature extraction shared by training and the web backend."""
import re

FEATURE_NAMES = ["length", "uppercase", "lowercase", "numeric", "special"]


def extract_features(password: str) -> list:
    """Return [length, uppercase, lowercase, numeric, special] counts."""
    return [
        len(password),
        sum(c.isupper() for c in password),
        sum(c.islower() for c in password),
        sum(c.isdigit() for c in password),
        len(re.findall(r"[^A-Za-z0-9]", password)),
    ]


def rule_label(password: str) -> int:
    """Strength label from length AND character variety (0=Weak, 1=Medium, 2=Strong).

    The original dataset labels depend on length only, so we rebuild the label
    from length + the 4 character types.
      - under 8 characters is always Weak
      - length points: 8-11 -> 1, 12-15 -> 2, 16+ -> 3
      - variety points: +1 for each of lowercase, uppercase, number, special
      - total <= 2 Weak, 3-5 Medium, 6+ Strong
    """
    n = len(password)
    if n < 8:
        return 0
    length_pts = 1 if n < 12 else 2 if n < 16 else 3
    variety = (any(c.islower() for c in password) + any(c.isupper() for c in password)
               + any(c.isdigit() for c in password) + any(not c.isalnum() for c in password))
    total = length_pts + variety
    return 0 if total <= 2 else 1 if total <= 5 else 2
