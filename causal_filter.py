from nlp_analyzer import attribution_score

THRESHOLD = 1


def causal_filter(original_output, ablated_output):

    # ---- safety check ----
    if original_output is None or ablated_output is None:
        return "Insufficient data for causal comparison.", False

    original_score = attribution_score(original_output)
    ablated_score = attribution_score(ablated_output)

    difference = abs(original_score - ablated_score)

    if difference >= THRESHOLD:
        return ablated_output, True

    return original_output, False