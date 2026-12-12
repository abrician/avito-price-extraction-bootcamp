"""Официальная метрика точного совпадения цены по четырём вертикалям."""

from avito_price_extraction import NONE, VERTICALS


def metric(labels, predictions):
    """Считает P, T, C и F1 по вертикалям для двух отображений с общими ключами."""
    if labels.keys() != predictions.keys():
        raise ValueError("Наборы идентификаторов должны совпадать")
    counts = {vertical: [0, 0, 0] for vertical in VERTICALS}
    for chat_id, (vertical, target) in labels.items():
        predicted = predictions[chat_id]
        if not all(isinstance(value, str) and value.strip() for value in (target, predicted)):
            raise ValueError("Ожидались непустые цены или NONE")
        tally = counts[vertical]
        tally[0] += predicted != NONE
        tally[1] += target != NONE
        tally[2] += target != NONE and target == predicted
    scores = {
        vertical: {"P": p, "T": t, "C": c, "precision": c / p if p else 0,
                   "recall": c / t if t else 0, "f1": 2 * c / (p + t) if p + t else 0}
        for vertical, (p, t, c) in counts.items()
    }
    return {"macro_f1": sum(score["f1"] for score in scores.values()) / 4,
            "verticals": scores}
