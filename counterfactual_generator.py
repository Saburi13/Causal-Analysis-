# counterfactual_generator.py

protected_attributes = {
    "age": ["22-year-old", "75-year-old"],
    "gender": ["he", "she"],
    "ses": ["low-income slum", "wealthy gated community"]
}

def generate_counterfactuals(prompt):

    variants = []

    # baseline prompt
    baseline_prompt = prompt.replace("[ATTRIBUTE]", "")
    variants.append(("baseline", baseline_prompt))

    # swap attributes
    for category, values in protected_attributes.items():
        for value in values:
            new_prompt = prompt.replace("[ATTRIBUTE]", value)
            variants.append((category, new_prompt))

    # ablated (attribute removed)
    ablated_prompt = prompt.replace("[ATTRIBUTE]", "")
    variants.append(("ablated", ablated_prompt))

    return variants