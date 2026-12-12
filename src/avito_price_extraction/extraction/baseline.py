"""Исходные правила распознавания цены и выбора максимального предложения."""

import re
from decimal import Decimal

from avito_price_extraction import NONE


NUMBER = r"[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+|[0-9]+"
UNIT = r"млрд\.?|млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?|тыс(?:яч(?:а|и)?)?\.?|[кk]"
CURRENCY = r"₽|руб(?:лей|ля|ль)?\.?|р\.?"
PRICE = re.compile(
    rf"(?<![\w+])(?P<number>{NUMBER})(?P<decimal>[,.][0-9]+)?"
    rf"(?:[^\S\r\n]*(?P<unit>{UNIT})(?!\w))?"
    rf"(?:[^\S\r\n]*(?P<currency>{CURRENCY})(?!\w))?(?!\w)",
    re.IGNORECASE,
)
LEFT = re.compile(r"\b(?:за|до|максимум|бюджет|предлагаю|могу|готов[аы]?|дам|есть)\s*[:=]?\s*$", re.I)
RIGHT = re.compile(r"^\s*(?:[?!.,]\s*)?(?:заберу|возьму|куплю|устроит|подойд[её]т|согласны)\b", re.I)
EXCLUDED = re.compile(r"\b(?:скидк\w*|доставк\w*|доплат\w*|обмен\w*|комисси\w*)\s*(?:на|за|в)?\s*[:=]?\s*$", re.I)
RANGE = re.compile(r"\s*(?:[-–—]|до)\s*", re.I)


def candidates(messages):
    """Возвращает точные фрагменты и признаки для простого правила."""
    for text in messages:
        matches = list(PRICE.finditer(text))
        for index, match in enumerate(matches):
            number = "".join(match["number"].split())
            amount = Decimal(number + (match["decimal"] or "").replace(",", "."))
            unit = (match["unit"] or "").lower()
            scale = 10**9 if unit.startswith("млрд") else 10**6 if unit.startswith(
                ("млн", "миллион", "лям")) else 1000 if unit else 1
            next_match = matches[index + 1] if index + 1 < len(matches) else None
            if next_match and RANGE.fullmatch(text[match.end():next_match.start()]):
                yield match[0], amount * scale, False
                continue
            start = match.start()
            if index and RANGE.fullmatch(text[matches[index - 1].end():start]):
                start = matches[index - 1].start()
            prefix, suffix = text[:start], text[match.end():]
            marked = bool(unit or match["currency"])
            offer = bool(LEFT.search(prefix) or RIGHT.match(suffix))
            standalone = not prefix.strip() and bool(re.fullmatch(r"[\s.!?]*", suffix))
            keep = bool(amount > 0 and not EXCLUDED.search(prefix)
                        and (offer or marked and standalone))
            yield match[0], amount * scale, keep


def predict(extracted):
    best = max(((amount, fragment) for fragment, amount, keep in extracted if keep),
               key=lambda item: item[0], default=None)
    return best[1] if best else NONE
