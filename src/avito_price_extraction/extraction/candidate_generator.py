"""Извлечение кандидатов с точными координатами и признаками для ML."""

import re
from dataclasses import dataclass
from decimal import Decimal

from avito_price_extraction import NONE
from avito_price_extraction.extraction.baseline import EXCLUDED, LEFT, PRICE, RIGHT, candidates

CONFIGS = ("legacy", "numeric", "words", "composite")
SCHEMA_VERSION = 1
H = r"[^\S\r\n]"
SCALES = {
    1000: r"тыс(?:яч(?:а|и|у|ь)?)?\.?|тыщ(?:а|и|у)?|косар(?:ь|я|ей)|[кk]",
    1000000: r"млн\.?|мл\.|миллион(?:а|ов)?|мильон(?:а|ов)?|лям(?:а|ов)?|лимон(?:а|ов)?|[мm]",
    1000000000: r"млрд\.?|миллиард(?:а|ов)?",
}
SCALE_PATTERNS = [(scale, re.compile(pattern, re.I)) for scale, pattern in SCALES.items()]
UNIT = "|".join(SCALES.values())
RUBLES = r"₽|руб(?:лей|ля|ль|л)?\.?|р\.?|rub|rur"
CURRENCY = rf"{RUBLES}|\$|€|usd|eur|доллар(?:а|ов)?|евро|у\.{H}*е\.?"
THOUSAND_RUBLES = rf"т\.?{H}*р(?:уб(?:лей|ля|ль)?)?\.?"
SUFFIX = (
    rf"(?P<combined>{THOUSAND_RUBLES})(?!\w)"
    rf"|(?P<unit>{UNIT})(?!\w)(?:{H}*(?P<currency>{CURRENCY})(?!\w))?"
    rf"|(?P<only_currency>{CURRENCY})(?!\w)"
)
NUMBER = (rf"(?:\d{{1,3}}(?:\.\d{{3}}){{2,}}|\d{{1,3}}(?:,\d{{3}}){{2,}}"
          rf"|\d{{1,4}}(?:{H}+\d{{3}})+|\d+)(?:[.,]\d+)?")
NUMERIC = re.compile(
    rf"(?<![\w+])(?P<number>{NUMBER})(?:{H}*(?:{SUFFIX}))?(?!\w)", re.I,
)
RANGE = re.compile(r"\s*(?:[-–—−]|до)\s*", re.I)
RATE = re.compile(rf"{H}*(?:[/\\]|\bв\s+|\bза\s+)\s*(?:мес(?:яц)?\.?|сутки|день|час)\b\.?", re.I)
STANDALONE = re.compile(r"[\s.!?]*")


def word_values(words, values):
    return dict(zip(words.split(), values, strict=True))


SMALL = word_values(
    "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать "
    "двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
    range(20),
)
SMALL.update(одна=1, одну=1, две=2)
TENS = word_values(
    "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто", range(20, 100, 10),
)
HUNDREDS = word_values(
    "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот", range(100, 1000, 100),
)
WORD_VALUE = SMALL | TENS | HUNDREDS | {"полтора": Decimal("1.5"), "полторы": Decimal("1.5")}
WORD_SCALE = {"сотня": 100, "сотню": 100, "сотни": 100, "сотен": 100,
              "полсотни": 50, "полтысячи": 500, "полмиллиона": 500000}
BARE_SCALE_WORDS = r"тысяч[ау]|тыщ[ау]|миллион|лям|сотня|сотню|полсотни|полтысячи|полмиллиона"


def alternatives(words):
    return "(?:" + "|".join(sorted(words, key=len, reverse=True)) + ")"


WORD_NUMBER = (
    rf"(?:{alternatives(HUNDREDS)}(?:{H}+{alternatives(TENS)}"
    rf"(?:{H}+{alternatives(k for k, v in SMALL.items() if 0 < v < 10)})?"
    rf"|{H}+{alternatives(SMALL)})?"
    rf"|{alternatives(TENS)}(?:{H}+{alternatives(k for k, v in SMALL.items() if 0 < v < 10)})?"
    rf"|{alternatives([*SMALL, 'полтора', 'полторы'])})(?!\w)"
)
WORDS = re.compile(
    rf"(?<!\w)(?:(?P<number>{WORD_NUMBER})(?:{H}+(?:(?:{SUFFIX})|"
    rf"(?P<hundred>сот(?:ня|ню|ни|ен))(?!\w)))?"
    rf"|(?P<bare>{BARE_SCALE_WORDS})(?!\w)(?:{H}*(?P<bare_currency>{CURRENCY})(?!\w))?)", re.I,
)


@dataclass(frozen=True, slots=True)
class Candidate:
    text: str
    message_index: int
    start: int
    end: int
    value: Decimal | None
    mantissa: Decimal | None
    scale_ambiguous: bool
    vertical: str
    previous_message: tuple[bool, str] | None
    next_message: tuple[bool, str] | None
    left_context: str
    right_context: str
    source: str
    left_offer: bool
    right_offer: bool
    excluded_context: bool
    standalone: bool
    range_lower: bool
    range_upper: bool
    legacy_keep: bool


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    mantissa: Decimal | None
    scale: int | None
    ambiguous_number: bool = False

    @property
    def value(self):
        if self.mantissa is None or self.scale is None or self.ambiguous_number:
            return None
        return self.mantissa * self.scale


def explicit_scale(unit):
    return next(scale for scale, pattern in SCALE_PATTERNS if pattern.fullmatch(unit))


def parse_number(raw):
    number = "".join(raw.split())
    # Две и более одинаковые трёхзначные группы считаем разделителями разрядов.
    for separator, escaped in ((".", r"\."), (",", ",")):
        grouped = re.fullmatch(rf"(\d{{1,3}}(?:{escaped}\d{{3}}){{2,}})(?:[.,](\d+))?", number)
        if grouped:
            integer = grouped[1].replace(separator, "")
            return Decimal(integer + ("." + grouped[2] if grouped[2] else "")), False
    ambiguous = bool(re.fullmatch(r"\d{1,3}[.,]\d{3}", number)) and raw == number
    return Decimal(number.replace(",", ".")), ambiguous


def make_span(start, end, amount, unit_scale=None, currency=False, ambiguous=False):
    scale = unit_scale
    if scale is None and (currency or amount >= 1000):
        scale = 1
    return Span(start, end, amount, scale, ambiguous)


def legacy_span(match):
    amount, ambiguous = parse_number((match["number"] or "") + (match["decimal"] or ""))
    unit = match["unit"]
    return make_span(match.start(), match.end(), amount, explicit_scale(unit) if unit else None,
                     bool(match["currency"]), ambiguous and not unit)


def matched_spans(text, match, words=False):
    groups = match.groupdict()
    start, end = match.span()
    bare = groups.get("bare")
    if bare:
        normalized = bare.casefold()
        amount = Decimal(WORD_SCALE[normalized] if normalized in WORD_SCALE
                         else explicit_scale(normalized))
        variants = [Span(start, end, amount, 1), Span(start, match.end("bare"), amount, 1)]
        if text[end - 1] == ".":
            variants.append(Span(start, end - 1, amount, 1))
        return variants
    raw_number = match["number"]
    amount, ambiguous = ((sum(WORD_VALUE[word] for word in raw_number.casefold().split()), False)
                         if words else parse_number(raw_number))
    numeric_end = match.end("number")
    unit = groups["unit"]
    hundred = groups.get("hundred")
    unit_scale = (1000 if groups["combined"] else 100 if hundred else
                  explicit_scale(unit) if unit else None)
    currency = groups["currency"] or groups["only_currency"] or groups["combined"]
    # Одиночное «м» также обозначает метры, если рядом нет валюты.
    ambiguous_unit = unit and unit.casefold() in ("м", "m") and not currency
    primary = make_span(start, end, amount, unit_scale, bool(currency),
                        bool(ambiguous_unit or ambiguous and not unit_scale))
    variants = [primary]
    if end > numeric_end:
        variants.append(make_span(start, numeric_end, amount, ambiguous=ambiguous))
    if unit and groups["currency"]:
        unit_is_ambiguous = unit.casefold() in ("м", "m")
        variants.append(make_span(start, match.end("unit"), amount, unit_scale,
                                  ambiguous=unit_is_ambiguous))
    # Точка в сокращении может также быть точкой конца предложения.
    variants.extend(Span(span.start, span.end - 1, span.mantissa, span.scale, span.ambiguous_number)
                    for span in tuple(variants) if text[span.end - 1] == ".")
    return variants


def composite_spans(text, primary):
    """Соседние числовые компоненты, диапазоны и период оплаты."""
    for span in primary:
        rate = RATE.match(text, span.end)
        if rate:
            yield Span(span.start, rate.end(), span.mantissa, span.scale, span.ambiguous_number)
    for left, right in zip(primary, primary[1:]):
        gap = text[left.end:right.start]
        if RANGE.fullmatch(gap):
            # В составной форме значение соответствует верхней границе.
            yield Span(left.start, right.end, right.mantissa, right.scale, right.ambiguous_number)
        elif gap.isspace() and left.scale and right.scale and left.scale > right.scale:
            if left.mantissa is not None and right.mantissa is not None:
                right_amount = right.mantissa * right.scale
                # Признак неоднозначности не участвует в отборе фрагмента.
                if (right_amount < left.scale
                        and not (left.ambiguous_number and left.scale == 1)
                        and not (right.ambiguous_number and right.scale == 1)):
                    yield Span(left.start, right.end, left.mantissa * left.scale + right_amount,
                               1, left.ambiguous_number or right.ambiguous_number)


def message_spans(text, config):
    legacy_matches = list(PRICE.finditer(text))
    legacy = {match.span(): keep for match, (_, _, keep) in zip(
        legacy_matches, candidates((text,)), strict=True)}
    spans = {match.span(): (legacy_span(match), "legacy") for match in legacy_matches}
    primary = [span for span, _ in spans.values()]
    if config != "legacy":
        numeric_matches = [matched_spans(text, match) for match in NUMERIC.finditer(text)]
        primary = [variants[0] for variants in numeric_matches]
        for variants in numeric_matches:
            for span in reversed(variants):
                spans[(span.start, span.end)] = (span, "numeric")
    if config in ("words", "composite"):
        numeric_spans = [(span.start, span.end) for span in primary]
        for match in WORDS.finditer(text):
            # Пропускаем валютное слово, уже входящее в числовую сумму.
            if any(start <= match.start() < end for start, end in numeric_spans):
                continue
            variants = matched_spans(text, match, words=True)
            primary.append(variants[0])
            for span in reversed(variants):
                spans.setdefault((span.start, span.end), (span, "words"))
    primary.sort(key=lambda span: span.start)
    if config == "composite":
        for span in composite_spans(text, primary):
            spans.setdefault((span.start, span.end), (span, "composite"))
    lowers, uppers = set(), set()
    for left, right in zip(primary, primary[1:]):
        if left.end <= right.start and RANGE.fullmatch(text[left.end:right.start]):
            lowers.add(left.start)
            uppers.add(right.start)
    return spans, legacy, lowers, uppers


def generate_candidates(messages, vertical, config="composite"):
    """Координаты с нуля, end исключён. Индекс учитывает сообщения обеих сторон."""
    if config not in CONFIGS:
        raise ValueError(f"Неизвестная конфигурация извлечения: {config}")
    for index, (seller, text) in enumerate(messages):
        if seller:
            continue
        previous = messages[index - 1] if index else None
        following = messages[index + 1] if index + 1 < len(messages) else None
        spans, legacy, lowers, uppers = message_spans(text, config)
        for (start, end), (span, source) in sorted(spans.items()):
            prefix, suffix = text[:start], text[end:]
            yield Candidate(
                text[start:end], index, start, end, span.value, span.mantissa, span.value is None,
                vertical, previous, following, prefix[-160:], suffix[:160], source,
                bool(LEFT.search(prefix)), bool(RIGHT.match(suffix)),
                bool(EXCLUDED.search(prefix)),
                not prefix.strip() and bool(STANDALONE.fullmatch(suffix)),
                start in lowers, start in uppers, legacy.get((start, end), False),
            )


def candidate_labels(candidates, target):
    """Отдельная разметка в порядке списка. Все точные вхождения считаются положительными."""
    return [int(target != NONE and candidate.text == target) for candidate in candidates]
