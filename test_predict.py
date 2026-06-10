import json
import joblib
import numpy as np
import torch
import torch.nn as nn

class TextClassifierNN(nn.Module):
    def __init__(self, input_dim: int = 5000):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def load_artifacts():
    with open("model/model_config.json") as f:
        config = json.load(f)
    vectorizer = joblib.load("model/tfidf_vectorizer.pkl")
    model = TextClassifierNN(input_dim=config["input_dim"]) 
    model.load_state_dict(torch.load("model/detector_weights.pth", map_location="cpu"))
    model.eval()
    return vectorizer, model


def predict(text: str, vectorizer, model):
    x = vectorizer.transform([text]).toarray().astype(np.float32)
    tensor = torch.tensor(x)
    with torch.no_grad():
        prob_ai = float(model(tensor).item())
    prob_human = 1.0 - prob_ai
    return {"prob_ai": prob_ai, "prob_human": prob_human}


if __name__ == "__main__":
    vectorizer, model = load_artifacts()
    samples = [
        "Hoy fui al supermercado y compré frutas para la semana.",
        "Es importante destacar que la inteligencia artificial ha transformado múltiples sectores.",
    ]
    for s in samples:
        r = predict(s, vectorizer, model)
        print(f"Texto: {s}")
        print(f"  Prob IA: {r['prob_ai']:.4f}  |  Prob Humano: {r['prob_human']:.4f}\n")