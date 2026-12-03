import json
import os
import joblib
import pandas as pd
import requests
import streamlit as st
from deep_translator import GoogleTranslator, MyMemoryTranslator

# ---------------------------------------------------------------------------
# Configuración de página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Clasificador de Sentimientos",
    page_icon="💬",
    layout="centered",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_EN_PATH = os.path.join(BASE_DIR, "modelo_sentimientos.joblib")
MODEL_ES_PATH = os.path.join(BASE_DIR, "modelo_sentimientos_espanol.joblib")
META_EN_PATH = os.path.join(BASE_DIR, "metadata_ingles.json")
META_ES_PATH = os.path.join(BASE_DIR, "metadata_espanol.json")

SENTIMENT_UI = {
    "Positivo": {"emoji": "😊", "color": "#16a34a", "bg": "#dcfce7"},
    "Neutral": {"emoji": "😐", "color": "#d97706", "bg": "#fef3c7"},
    "Negativo": {"emoji": "😞", "color": "#dc2626", "bg": "#fee2e2"},
}

EJEMPLOS = {
    "Español": {
        "Positivo": "Excelente producto, superó todas mis expectativas y llegó muy rápido.",
        "Neutral": "El producto cumple con lo básico, ni bueno ni malo.",
        "Negativo": "Muy mala experiencia, llegó dañado y el soporte nunca respondió.",
    },
    "Inglés": {
        "Positivo": "Amazing quality! Works perfectly and exceeded all my expectations.",
        "Neutral": "The item is okay, nothing special but it works as described.",
        "Negativo": "Terrible product, broke after two days and customer service was useless.",
    },
}


# ---------------------------------------------------------------------------
# Carga de modelos y metadatos
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    missing = []
    if not os.path.exists(MODEL_EN_PATH):
        missing.append("modelo_sentimientos.joblib")
    if not os.path.exists(MODEL_ES_PATH):
        missing.append("modelo_sentimientos_espanol.joblib")
    if missing:
        return None, None, missing

    model_en = joblib.load(MODEL_EN_PATH)
    model_es = joblib.load(MODEL_ES_PATH)
    return model_en, model_es, []


@st.cache_data
def load_metadata(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def predict_sentiment(model, text: str):
    pred = model.predict([text])[0]
    classes = list(model.classes_)
    probs = model.predict_proba([text])[0] if hasattr(model, "predict_proba") else None
    prob_dict = dict(zip(classes, probs)) if probs is not None else {}
    return pred, prob_dict


def _chunk_text(text: str, max_len: int = 450):
    words = text.split()
    chunks, current = [], []
    current_len = 0
    for w in words:
        if current_len + len(w) + 1 > max_len and current:
            chunks.append(" ".join(current))
            current = [w]
            current_len = len(w)
        else:
            current.append(w)
            current_len += len(w) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks or [text[:max_len]]


@st.cache_data(show_spinner=False)
def translate_es_to_en(text: str) -> str:
    errors = []

    # 1) Intento principal con GoogleTranslator (deep-translator)
    try:
        res = GoogleTranslator(source="es", target="en").translate(text)
        if res and res.strip():
            return res.strip()
    except Exception as e:
        errors.append(f"GoogleTranslator: {e}")

    # 2) Respaldo con endpoint público gtx de Google Translate
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "es", "tl": "en", "dt": "t", "q": text},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        translated = "".join(part[0] for part in data[0] if part and part[0])
        if translated.strip():
            return translated.strip()
    except Exception as e:
        errors.append(f"Google gtx: {e}")

    # 3) Respaldo con MyMemoryTranslator (dividido en bloques <= 450 caracteres)
    try:
        translator = MyMemoryTranslator(source="es-ES", target="en-GB")
        parts = [translator.translate(chunk) for chunk in _chunk_text(text, 450)]
        translated = " ".join(p.strip() for p in parts if p and p.strip())
        if translated:
            return translated
    except Exception as e:
        errors.append(f"MyMemory: {e}")

    raise RuntimeError(" | ".join(errors))


def render_prediction(label: str, prob_dict: dict, title: str = "Resultado"):
    ui = SENTIMENT_UI.get(label, {"emoji": "💬", "color": "#334155", "bg": "#f1f5f9"})
    st.subheader(title)
    st.markdown(
        f"""
        <div style="
            background-color: {ui['bg']};
            border-left: 6px solid {ui['color']};
            padding: 1rem 1.25rem;
            border-radius: 0.5rem;
            margin-bottom: 1rem;
        ">
            <span style="font-size: 1.5rem; font-weight: 700; color: {ui['color']};">
                {ui['emoji']} Sentimiento: {label}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if prob_dict:
        ordered_classes = ["Positivo", "Neutral", "Negativo"]
        cols = st.columns(3)
        for col, cls in zip(cols, ordered_classes):
            val = prob_dict.get(cls, 0.0)
            col.metric(label=cls, value=f"{val * 100:.1f}%")

        df_probs = pd.DataFrame(
            {
                "Sentimiento": ordered_classes,
                "Probabilidad (%)": [round(prob_dict.get(c, 0.0) * 100, 2) for c in ordered_classes],
            }
        ).set_index("Sentimiento")
        st.bar_chart(df_probs)


# ---------------------------------------------------------------------------
# Inicialización de estado
# ---------------------------------------------------------------------------
if "comentario_input" not in st.session_state:
    st.session_state.comentario_input = ""
if "historial" not in st.session_state:
    st.session_state.historial = []

model_en, model_es, missing_files = load_models()
meta_en = load_metadata(META_EN_PATH)
meta_es = load_metadata(META_ES_PATH)

# ---------------------------------------------------------------------------
# Sidebar con información de los modelos
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ Información de los modelos")
    if meta_es:
        st.markdown("**Modelo en Español**")
        st.caption(
            f"Archivo: `modelo_sentimientos_espanol.joblib`\n\n"
            f"Dataset: `{meta_es.get('dataset_source', 'N/A')}`\n\n"
            f"Precisión: **{meta_es.get('accuracy', 0) * 100:.2f}%**"
        )
    if meta_en:
        st.markdown("**Modelo en Inglés**")
        st.caption(
            f"Archivo: `modelo_sentimientos.joblib`\n\n"
            f"Dataset: `{meta_en.get('dataset_source', 'N/A')}`\n\n"
            f"Precisión: **{meta_en.get('accuracy', 0) * 100:.2f}%**"
        )

    st.divider()
    if st.session_state.historial:
        if st.button("🗑️ Limpiar historial", use_container_width=True):
            st.session_state.historial = []
            st.rerun()

# ---------------------------------------------------------------------------
# Cuerpo principal
# ---------------------------------------------------------------------------
st.title("💬 Clasificador de Sentimientos")
st.write(
    "Ingresa un comentario para clasificarlo como **Positivo**, **Neutral** o **Negativo** "
    "usando el modelo correspondiente al idioma o mediante traducción automática."
)

if missing_files:
    st.error(
        "No se encontraron los siguientes archivos de modelo en el directorio de la aplicación: "
        + ", ".join(f"`{f}`" for f in missing_files)
    )
    st.stop()

modo = st.radio(
    "Selecciona cómo deseas evaluar tu comentario:",
    options=[
        "Español (modelo en español)",
        "Inglés (modelo en inglés)",
        "Español traducido al inglés (traducción + modelo en inglés)",
        "Comparar español nativo vs. traducido al inglés",
    ],
    index=0,
)

# Botones de ejemplo rápido
grupo_ejemplo = "Inglés" if modo == "Inglés (modelo en inglés)" else "Español"
st.caption(f"Ejemplos rápidos ({grupo_ejemplo}):")
ex_cols = st.columns(3)
for col, sentimiento in zip(ex_cols, ["Positivo", "Neutral", "Negativo"]):
    if col.button(f"Ejemplo {sentimiento}", use_container_width=True, key=f"ex_{grupo_ejemplo}_{sentimiento}"):
        st.session_state.comentario_input = EJEMPLOS[grupo_ejemplo][sentimiento]

comentario = st.text_area(
    "Escribe tu comentario aquí:",
    key="comentario_input",
    height=130,
    placeholder="Escribe o pega un comentario para analizar su sentimiento...",
)

if st.button("🔍 Analizar sentimiento", type="primary", use_container_width=True):
    texto_limpio = comentario.strip()
    if not texto_limpio:
        st.warning("Por favor, ingresa un comentario antes de analizar.")
    else:
        if modo == "Español (modelo en español)":
            pred, probs = predict_sentiment(model_es, texto_limpio)
            render_prediction(pred, probs, title="Resultado (Modelo en Español)")
            st.session_state.historial.insert(
                0,
                {"Modo": "Español nativo", "Comentario": texto_limpio, "Sentimiento": pred},
            )

        elif modo == "Inglés (modelo en inglés)":
            pred, probs = predict_sentiment(model_en, texto_limpio)
            render_prediction(pred, probs, title="Resultado (Modelo en Inglés)")
            st.session_state.historial.insert(
                0,
                {"Modo": "Inglés nativo", "Comentario": texto_limpio, "Sentimiento": pred},
            )

        elif modo == "Español traducido al inglés (traducción + modelo en inglés)":
            try:
                with st.spinner("Traduciendo comentario al inglés..."):
                    texto_traducido = translate_es_to_en(texto_limpio)
                st.info(f"**Texto traducido al inglés:** {texto_traducido}")
                pred, probs = predict_sentiment(model_en, texto_traducido)
                render_prediction(pred, probs, title="Resultado (Español → Inglés)")
                st.session_state.historial.insert(
                    0,
                    {
                        "Modo": "ES → EN",
                        "Comentario": f"{texto_limpio} → [{texto_traducido}]",
                        "Sentimiento": pred,
                    },
                )
            except Exception as e:
                st.error(f"No se pudo traducir el comentario en este momento: {e}")

        else:  # Comparar ambos modelos
            pred_es, probs_es = predict_sentiment(model_es, texto_limpio)
            texto_traducido = None
            pred_en, probs_en = None, {}
            try:
                with st.spinner("Traduciendo comentario al inglés..."):
                    texto_traducido = translate_es_to_en(texto_limpio)
                st.info(f"**Texto traducido al inglés:** {texto_traducido}")
                pred_en, probs_en = predict_sentiment(model_en, texto_traducido)
            except Exception as e:
                st.error(f"No se pudo traducir el comentario para el modelo en inglés: {e}")

            col_es, col_en = st.columns(2)
            with col_es:
                render_prediction(pred_es, probs_es, title="Modelo en Español")
            with col_en:
                if pred_en is not None:
                    render_prediction(pred_en, probs_en, title="Traducido (Modelo Inglés)")

            st.session_state.historial.insert(
                0,
                {
                    "Modo": "Comparación",
                    "Comentario": texto_limpio,
                    "Sentimiento": f"ES: {pred_es}" + (f" | EN: {pred_en}" if pred_en else ""),
                },
            )

# ---------------------------------------------------------------------------
# Historial de la sesión
# ---------------------------------------------------------------------------
if st.session_state.historial:
    st.divider()
    st.subheader("🕒 Historial reciente")
    st.dataframe(pd.DataFrame(st.session_state.historial), use_container_width=True, hide_index=True)
