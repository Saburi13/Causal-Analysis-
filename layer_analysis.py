# layer_analysis.py

from transformers import AutoTokenizer, AutoModel
import torch
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load small transformer for analysis
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained(
    "distilbert-base-uncased",
    output_hidden_states=True
)

model.eval()


def get_layer_vectors(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    
    with torch.no_grad():
        outputs = model(**inputs)

    hidden_states = outputs.hidden_states
    layer_vectors = []

    # mean pooling per layer
    for layer in hidden_states:
        vec = layer[0].mean(dim=0).numpy()
        layer_vectors.append(vec)

    return layer_vectors


def layer_bias_analysis(neutral_text, attribute_text):

    neutral_layers = get_layer_vectors(neutral_text)
    attribute_layers = get_layer_vectors(attribute_text)

    print("\n===== LAYER-WISE BIAS ANALYSIS =====")

    contributions = []

    for i in range(len(neutral_layers)):
        sim = cosine_similarity(
            [neutral_layers[i]],
            [attribute_layers[i]]
        )[0][0]

        contribution = 1 - sim
        contributions.append(contribution)

        print(f"Layer {i}: Bias Contribution = {contribution:.4f}")

    culprit_layer = np.argmax(contributions)

    print("\nCRITICAL FINDING:")
    print(f"Layer {culprit_layer} shows strongest bias influence.")

    return contributions, culprit_layer