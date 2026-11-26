from datetime import datetime
import joblib
from groq import Groq
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Mantenimiento Predictivo Industrial", layout="wide"
)


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")


def generar_dictamen_o_ot(
    estado: int,
    probs: list[float],
    temp: float,
    vib: float,
    horas: float,
    presion: float,
):
    try:
        api_key = st.secrets["GROQ_API_KEY"]
        if not api_key:
            raise ValueError("GROQ_API_KEY vacía.")

        client = Groq(api_key=api_key)
        modelos_activos = [
            m.id
            for m in client.models.list().data
            if not any(
                x in m.id.lower()
                for x in ["whisper", "guard", "tts", "playai", "embed"]
            )
        ]
        if not modelos_activos:
            raise RuntimeError("No se encontraron modelos de chat activos.")

        modelo_groq = next(
            (m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0]
        )

        system_prompt = (
            "Eres Jefe de Mantenimiento Industrial en una planta de manufactura automatizada. "
            "Analiza telemetría de maquinaria y el estado predicho (0 = Operación Normal, "
            "1 = Mantenimiento Preventivo, 2 = Fallo Crítico). "
            "REGLAS ESTRICTAS:\n"
            "- Si el estado es 0: emite ÚNICAMENTE un dictamen breve de monitoreo preventivo.\n"
            "- Si el estado es 1 o 2: genera una Orden de Trabajo en Markdown que incluya exactamente "
            "estas secciones: **Folio**, **Diagnóstico**, **3 Acciones Técnicas** (numeradas del 1 al 3) "
            "y **Equipo de Seguridad (EPP)**. Si el estado es 2, enfatiza paro inmediato y protocolo de seguridad."
        )

        folio = f"OT-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        user_prompt = (
            f"Folio sugerido: {folio}\n"
            f"Estado predicho: {estado}\n"
            f"Probabilidades [Estado 0, Estado 1, Estado 2]: "
            f"[{probs[0]*100:.1f}%, {probs[1]*100:.1f}%, {probs[2]*100:.1f}%]\n"
            f"Lecturas actuales: temperatura={temp} °C, vibracion={vib} mm/s, "
            f"horas_operacion={horas} hrs, presion={presion} PSI."
        )

        resp = client.chat.completions.create(
            model=modelo_groq,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content, modelo_groq, None

    except Exception as e:
        return None, None, str(e)


st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")
st.caption(
    "Diagnóstico con Random Forest + Dictamen / Orden de Trabajo con Groq"
)

modelo = cargar_modelo()

st.sidebar.header("🎛️ Lecturas de Sensores")
temperatura = st.sidebar.slider(
    "Temperatura (°C)", min_value=30.0, max_value=130.0, value=60.0, step=0.5
)
vibracion = st.sidebar.slider(
    "Vibración (mm/s)", min_value=0.0, max_value=15.0, value=1.5, step=0.1
)
horas = st.sidebar.slider(
    "Horas de Operación", min_value=0.0, max_value=6000.0, value=300.0, step=10.0
)
presion = st.sidebar.slider(
    "Presión (PSI)", min_value=40.0, max_value=200.0, value=92.0, step=0.5
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

df_entrada = pd.DataFrame(
    [
        {
            "temperatura_c": temperatura,
            "vibracion_mms": vibracion,
            "horas_operacion": horas,
            "presion_psi": presion,
        }
    ]
)

prediccion = int(modelo.predict(df_entrada)[0])
probabilidades = modelo.predict_proba(df_entrada)[0]

st.divider()
st.subheader("📡 Diagnóstico del Modelo")

prob_texto = (
    f"Probabilidades → Normal (0): **{probabilidades[0]*100:.1f}%** | "
    f"Preventivo (1): **{probabilidades[1]*100:.1f}%** | "
    f"Crítico (2): **{probabilidades[2]*100:.1f}%**"
)

if prediccion == 0:
    st.success(f"**Estado 0 — Operación Normal**\n\n{prob_texto}")
elif prediccion == 1:
    st.warning(f"**Estado 1 — Mantenimiento Preventivo**\n\n{prob_texto}")
else:
    st.error(f"**Estado 2 — Fallo Crítico**\n\n{prob_texto}")

st.divider()
st.subheader("📋 Dictamen / Orden de Trabajo (Groq)")

documento, modelo_usado, error_groq = generar_dictamen_o_ot(
    prediccion, probabilidades, temperatura, vibracion, horas, presion
)

if error_groq:
    st.warning(
        f"⚠️ No se pudo generar la respuesta con Groq ({error_groq}). "
        "El diagnóstico de Machine Learning sigue activo y disponible arriba."
    )
else:
    st.caption(f"Modelo Groq utilizado: `{modelo_usado}`")
    st.markdown(documento)