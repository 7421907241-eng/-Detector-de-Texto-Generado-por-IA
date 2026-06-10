"""
train_model.py — Entrena una red neuronal densa para detectar texto IA vs Humano.

ARQUITECTURA DE LA RED (TextClassifierNN):
  Entrada:  TF-IDF vector  →  5000 dimensiones
  Capa 1:   Linear(5000 → 512) + BatchNorm1d + ReLU + Dropout(0.4)
  Capa 2:   Linear(512  → 128) + BatchNorm1d + ReLU + Dropout(0.3)
  Capa 3:   Linear(128  →  64) + ReLU
  Salida:   Linear(64   →   1) + Sigmoid  → probabilidad [0,1]
  
  Total de parámetros: ~2.6 M
  Label: 1 = IA,  0 = Humano
"""

import os
import json
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ──────────────────────────────────────────────────────────────
# 1. DATASET DE JUGUETE
#    Textos en español representativos de cada clase.
#    Para producción: reemplaza con un CSV/JSON más grande.
# ──────────────────────────────────────────────────────────────

TEXTS_AI = [
    "Es importante destacar que la inteligencia artificial ha transformado significativamente múltiples sectores.",
    "Además, cabe señalar que el aprendizaje automático permite identificar patrones complejos en grandes volúmenes de datos.",
    "En conclusión, los modelos de lenguaje natural han alcanzado niveles de rendimiento notables en diversas tareas.",
    "Por otro lado, es fundamental considerar las implicaciones éticas del uso de la IA en la toma de decisiones.",
    "Asimismo, resulta evidente que la automatización generará cambios estructurales en el mercado laboral.",
    "En primer lugar, se debe analizar el impacto de los algoritmos en la privacidad de los usuarios.",
    "Del mismo modo, la implementación de redes neuronales profundas requiere grandes recursos computacionales.",
    "En este sentido, se puede observar que la tokenización es un paso clave en el procesamiento del lenguaje.",
    "Finalmente, el uso de embeddings permite representar el significado semántico de las palabras.",
    "No obstante, es necesario validar los modelos con datos representativos de la población objetivo.",
    "Cabe destacar que la regularización L2 reduce el sobreajuste en redes neuronales profundas.",
    "En resumen, el preprocesamiento de texto incluye normalización, eliminación de stopwords y stemming.",
    "De esta manera, los transformers han superado a las arquitecturas recurrentes en muchas benchmarks.",
    "Por lo tanto, la atención multi-cabeza captura dependencias contextuales a larga distancia.",
    "Es importante resaltar que el fine-tuning sobre datos específicos mejora el rendimiento del modelo.",
    "Sin embargo, el ajuste de hiperparámetros sigue siendo un desafío en el entrenamiento profundo.",
    "A continuación se presenta un análisis exhaustivo de los principales métodos de clasificación de texto.",
    "En definitiva, la combinación de características léxicas y sintácticas mejora la discriminación del clasificador.",
    "Hay que destacar que los modelos generativos pueden producir texto coherente y fluido en múltiples idiomas.",
    "Se puede observar que la perplejidad es una métrica útil para evaluar modelos de lenguaje.",
    "Es fundamental comprender que el sesgo en los datos de entrenamiento afecta la equidad del modelo.",
    "Por otra parte, los modelos preentrenados reducen significativamente el tiempo de entrenamiento.",
    "En segundo lugar, la validación cruzada proporciona estimaciones más robustas del rendimiento.",
    "Resulta evidente que la diversidad del corpus mejora la capacidad de generalización del sistema.",
    "Cabe señalar que los transformers han revolucionado el campo del procesamiento del lenguaje natural.",
    "En tal sentido, la arquitectura encoder-decoder es ampliamente utilizada en traducción automática.",
    "Asimismo, es importante considerar el balance entre precisión y recall en tareas de clasificación.",
    "Del mismo modo, el gradiente descendente estocástico optimiza los parámetros de la red iterativamente.",
    "Finalmente, la interpretabilidad de los modelos es un área de investigación activa en IA.",
    "Es importante mencionar que el análisis de componentes principales reduce la dimensionalidad del espacio de características.",
]

TEXTS_HUMAN = [
    "hoy me levanté tardísimo, casi se me va el bus y llegué corriendo a clases jaja",
    "no entiendo nada de este tema, el profe explica muy rápido y ya me perdí",
    "ayer estuve hasta las 2am terminando el trabajo porque se me olvidó que era para hoy",
    "qué pereza esta lluvia, prefiero quedarme en casa con café y una película",
    "mi grupo no sirve, yo termino haciendo todo sola como siempre",
    "me parece que la IA no es tan difícil, solo hay que practicar bastante",
    "oye ¿ya viste el partido? estuvo brutal, no lo podía creer",
    "se me cayó el celular y se rajó la pantalla, qué mala suerte la mía",
    "el examen estuvo rarísimo, salieron preguntas que ni habíamos visto en clase",
    "voy a estudiar en serio esta vez... bueno, después de dormir un poco más",
    "me encanta cuando el código funciona al primer intento, aunque casi nunca pasa jaja",
    "no sé si estudiar ingeniería fue buena idea, pero ya estoy aquí así que",
    "el wifi de la uni falla siempre que más lo necesito, es increíble",
    "ayer encontré un bug estúpido que me tenía loco y era un punto y coma que faltaba",
    "oye me puedes explicar esto otra vez? lo leí tres veces y no entiendo nada",
    "qué hambre, ya es la 1 y todavía no he almorzado por estar en esto",
    "el dataset que nos dieron está todo desordenado, va a tocar limpiarlo bien",
    "a veces pienso que soy el único que no entiende esto y todos los demás sí",
    "la presentación me fue bien! me puse nervioso al inicio pero después ya",
    "mi computadora se apagó justo cuando iba a guardar y perdí todo lo que escribí",
    "¿alguien tiene apuntes de la clase del martes? fui pero no alcancé a escribir todo",
    "este ejercicio no me sale, llevo una hora y creo que voy más perdido que antes",
    "al fin terminé el proyecto! ya era hora, tenía tres semanas con eso encima",
    "me quedé dormido en la clase de las 7 otra vez, esa hora es muy temprano",
    "oye salió bien el parcial? yo creo que me fue medio, la verdad",
    "tengo que exponer el jueves y todavía no sé bien el tema, estoy preocupado",
    "esto de programar tiene sus momentos, cuando funciona da mucha satisfacción",
    "le pedí ayuda al profe y me explicó bien, ya lo entendí por fin",
    "mañana entrego y todavía me falta la mitad, hoy no duermo",
    "me alegra que el proyecto quedó bien, valió la pena tanto esfuerzo al final",
]

texts  = TEXTS_AI + TEXTS_HUMAN
labels = [1] * len(TEXTS_AI) + [0] * len(TEXTS_HUMAN)

# ──────────────────────────────────────────────────────────────
# 2. VECTORIZACIÓN TF-IDF
#    max_features=5000: vocabulario de las 5000 palabras más frecuentes.
#    ngram_range=(1,2): unigramas y bigramas para capturar frases.
#    sublinear_tf=True: amortigua el efecto de frecuencias muy altas.
# ──────────────────────────────────────────────────────────────

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    strip_accents="unicode",
    analyzer="word",
    min_df=1,
)

X = vectorizer.fit_transform(texts).toarray().astype(np.float32)
y = np.array(labels, dtype=np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"Dimensión de entrada TF-IDF: {X_train.shape[1]}")

# ──────────────────────────────────────────────────────────────
# 3. RED NEURONAL DENSA
# ──────────────────────────────────────────────────────────────

class TextClassifierNN(nn.Module):
    """
    Red neuronal densa de clasificación binaria (IA vs Humano).

    Capas:
      Input  →  5000  (vector TF-IDF)
      Capa 1 →   512  Linear + BatchNorm1d + ReLU + Dropout(0.4)
      Capa 2 →   128  Linear + BatchNorm1d + ReLU + Dropout(0.3)
      Capa 3 →    64  Linear + ReLU
      Output →     1  Linear + Sigmoid  (prob. de ser IA)
    """
    def __init__(self, input_dim: int = 5000):
        super().__init__()
        self.net = nn.Sequential(
            # ── Bloque 1 ──────────────────────────────────────
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            # ── Bloque 2 ──────────────────────────────────────
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            # ── Bloque 3 ──────────────────────────────────────
            nn.Linear(128, 64),
            nn.ReLU(),
            # ── Salida ────────────────────────────────────────
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDispositivo: {device}")

INPUT_DIM = X_train.shape[1]
model = TextClassifierNN(input_dim=INPUT_DIM).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"Parámetros totales: {total_params:,}")

# ──────────────────────────────────────────────────────────────
# 4. ENTRENAMIENTO
# ──────────────────────────────────────────────────────────────

EPOCHS    = 80
BATCH_SIZE = 16
LR        = 1e-3

X_tr = torch.tensor(X_train, dtype=torch.float32)
y_tr = torch.tensor(y_train, dtype=torch.float32)
X_te = torch.tensor(X_test,  dtype=torch.float32)
y_te = torch.tensor(y_test,  dtype=torch.float32)

train_ds = TensorDataset(X_tr, y_tr)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5)

print("\nEntrenando...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss  = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    scheduler.step()

    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            val_preds = (model(X_te.to(device)) >= 0.5).cpu().numpy().astype(int)
        acc = accuracy_score(y_te.numpy(), val_preds)
        print(f"  Epoch {epoch:3d}/{EPOCHS}  Loss: {epoch_loss/len(train_dl):.4f}  Val Acc: {acc:.2%}")

# ──────────────────────────────────────────────────────────────
# 5. EVALUACIÓN FINAL
# ──────────────────────────────────────────────────────────────

model.eval()
with torch.no_grad():
    test_probs = model(X_te.to(device)).cpu().numpy()
    test_preds = (test_probs >= 0.5).astype(int)

print("\n── Reporte de clasificación ──")
print(classification_report(y_te.numpy(), test_preds, target_names=["Humano", "IA"]))

# ──────────────────────────────────────────────────────────────
# 6. GUARDAR MODELO Y ARTEFACTOS
# ──────────────────────────────────────────────────────────────

os.makedirs("model", exist_ok=True)

# Pesos de PyTorch
torch.save(model.state_dict(), "model/detector_weights.pth")

# Configuración para reconstruir la red en app.py
config = {"input_dim": INPUT_DIM}
with open("model/model_config.json", "w") as f:
    json.dump(config, f)

# Vectorizador TF-IDF (scikit-learn)
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("\n✅ Archivos guardados en model/")
print("   - model/detector_weights.pth   (pesos PyTorch)")
print("   - model/model_config.json      (input_dim)")
print("   - model/tfidf_vectorizer.pkl   (TF-IDF scikit-learn)")
