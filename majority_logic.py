from collections import Counter

def get_majority_class(predictions):
    """
    Decide which ad class should be shown.
    - If only 1 person → return their class (e.g., male_21_35)
    - If multiple → return male_majority / female_majority / common
    """
    if not predictions:
        return None

    # If only one person → exact label
    if len(predictions) == 1:
        return predictions[0]

    # Multiple → majority gender
    male_count = sum(1 for p in predictions if p.startswith("male"))
    female_count = sum(1 for p in predictions if p.startswith("female"))

    if male_count > female_count:
        return "male_majority"
    elif female_count > male_count:
        return "female_majority"
    else:
        return "common"
