"""
app.py — Detector de Texto IA vs Humano
Streamlit · PyTorch · TF-IDF

Uso:
    


"""

import json
import joblib
import numpy as np
import torch
import torch.nn as nn
import streamlit as st

# ──────────────────────────────────────────────────────────────
# CONFIGURACIÓN DE PÁGINA
# ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Detector IA vs Humano",
    page_icon="🤖",
    layout="centered",
)

# ──────────────────────────────────────────────────────────────
# ARQUITECTURA (debe coincidir exactamente con train_model.py)
# ──────────────────────────────────────────────────────────────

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


# ──────────────────────────────────────────────────────────────
# CARGA DE MODELO (con caché para no recargar en cada interacción)
# ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_artifacts():
    """Carga el vectorizador TF-IDF y los pesos del modelo."""
    try:
        with open("model/model_config.json") as f:
            config = json.load(f)

        vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

        model = TextClassifierNN(input_dim=config["input_dim"])
        model.load_state_dict(
            torch.load("model/detector_weights.pth", map_location="cpu")
        )
        model.eval()
        return vectorizer, model, None

    except FileNotFoundError as e:
        return None, None, str(e)


vectorizer, model, load_error = load_artifacts()

# ──────────────────────────────────────────────────────────────
# FUNCIÓN DE PREDICCIÓN
# ──────────────────────────────────────────────────────────────

def predict(text: str) -> dict:
    """
    Transforma el texto con TF-IDF y retorna la probabilidad de ser IA.
    
    Pasos:
      1. TfidfVectorizer.transform(text)  →  vector 5000-d
      2. torch.tensor  →  red neuronal  →  sigmoid  →  prob [0,1]
    """
    x = vectorizer.transform([text]).toarray().astype(np.float32)
    tensor = torch.tensor(x)

    with torch.no_grad():
        prob_ai = float(model(tensor).item())

    prob_human = 1.0 - prob_ai

    if prob_ai >= 0.75:
        label, color, emoji = "Muy probablemente IA", "#e74c3c", "🔴"
    elif prob_ai >= 0.55:
        label, color, emoji = "Posible IA — revisar", "#e67e22", "🟠"
    elif prob_ai >= 0.38:
        label, color, emoji = "Incierto / Texto mixto", "#f1c40f", "🟡"
    else:
        label, color, emoji = "Probablemente Humano", "#2ecc71", "🟢"

    return {
        "prob_ai":    prob_ai,
        "prob_human": prob_human,
        "label":      label,
        "color":      color,
        "emoji":      emoji,
    }


# ──────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────

st.title("🤖 Detector de Texto Generado por IA")
st.markdown(
    "Ingresa cualquier texto en español y el modelo te dirá qué tan probable "
    "es que haya sido generado por una IA."
)
st.divider()

# Advertencia si el modelo no cargó
if load_error:
    st.error(
        f"**No se encontró el modelo entrenado.**\n\n"
        f"Ejecuta primero `python train_model.py` para generar los archivos en `model/`.\n\n"
        f"Error: `{load_error}`"
    )
    st.stop()

# ── Área de texto ──────────────────────────────────────────────
input_text = st.text_area(
    label="📝 Texto a analizar",
    placeholder="Pega aquí el texto que quieres evaluar...",
    height=200,
)

col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    analyze_btn = st.button("🔍 Analizar", use_container_width=True, type="primary")

# ── Resultados ─────────────────────────────────────────────────
if analyze_btn:
    text_clean = input_text.strip()

    if not text_clean:
        st.warning("Por favor escribe o pega un texto antes de analizar.")
    elif len(text_clean.split()) < 5:
        st.warning("El texto es muy corto. Intenta con al menos 5 palabras para un resultado más confiable.")
    else:
        with st.spinner("Analizando..."):
            result = predict(text_clean)

        st.divider()

        # Veredicto principal
        st.markdown(
            f"<h2 style='color:{result['color']}; text-align:center;'>"
            f"{result['emoji']} {result['label']}"
            f"</h2>",
            unsafe_allow_html=True,
        )

        # Barras de probabilidad
        st.markdown("#### Probabilidades")
        col_ai, col_human = st.columns(2)

        with col_ai:
            st.metric(label="🤖 Generado por IA", value=f"{result['prob_ai']:.1%}")
            st.progress(result["prob_ai"])

        with col_human:
            st.metric(label="🧑 Escrito por Humano", value=f"{result['prob_human']:.1%}")
            st.progress(result["prob_human"])

        # Detalle numérico en expander
        with st.expander("🔬 Ver detalles del análisis"):
            st.markdown(f"- **Palabras en el texto:** {len(text_clean.split())}")
            st.markdown(f"- **Probabilidad IA:** `{result['prob_ai']:.4f}`")
            st.markdown(f"- **Probabilidad Humano:** `{result['prob_human']:.4f}`")
            st.markdown(
                "**Nota:** Este modelo usa TF-IDF + red neuronal densa entrenada "
                "con un dataset de juguete. Para uso académico y exposición universitaria."
            )

        st.divider()

# ── Sidebar informativo ────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ Sobre el modelo")
    st.markdown("""
**Vectorización:** TF-IDF  
- Vocabulario: 5 000 tokens  
- N-gramas: (1, 2)  
- Normalización: sublineal  

**Arquitectura de la red:**  
```
Input  →  5000
Capa 1 →   512  + BN + ReLU + Dropout(0.4)
Capa 2 →   128  + BN + ReLU + Dropout(0.3)
Capa 3 →    64  + ReLU
Output →     1  + Sigmoid
```

**Framework:** PyTorch  
**Clases:** IA (1) / Humano (0)

---
Proyecto de exposición universitaria 🎓
    """)
