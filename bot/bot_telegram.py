import os
import tempfile
import pickle
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from openai import OpenAI
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================
# 1️⃣ Configuración inicial
# ==========================
load_dotenv()
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Inicializar cliente OpenAI
client = OpenAI(api_key=OPENAI_API_KEY)
print(OPENAI_API_KEY)
# Rutas del modelo y tokenizer
MODEL_PATH = "model/model_emergencias.h5"
TOKENIZER_PATH = "model/tokenizer.pkl"
LABEL_ENCODER_PATH = "model/label_encoder.pkl"
MAX_LEN = 30

# ==========================
# 2️⃣ Cargar modelo CNN y tokenizer
# ==========================
print("🧠 Cargando modelo de clasificación...")
model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)
with open(LABEL_ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)
print("✅ Modelo cargado correctamente.")

# ==========================
# 3️⃣ Funciones auxiliares
# ==========================
def transcribir_audio(file_path: str):
    """Transcribe audio a texto usando Whisper API"""
    try:
        with open(file_path, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file
            )
        return response.text
    except Exception as e:
        print(f"❌ Error al transcribir: {e}")
        return None


def predecir_emergencia(frase: str):
    """Clasifica el texto usando la CNN"""
    seq = tokenizer.texts_to_sequences([frase.lower()])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding='post')
    pred = model.predict(pad).argmax(axis=1)[0]
    categoria = label_encoder.classes_[pred]

    iconos = {
        "ambulancia": "🚑 Emergencia médica detectada",
        "bomberos": "🔥 Se requiere bomberos",
        "policia": "🚓 Se requiere intervención policial",
        "transito": "🚦 Reporte de tránsito",
        "ninguno": "✅ No se detectó emergencia, no sea pendejo, gracias"
    }
    return iconos.get(categoria, "❓ No identificado"), categoria

# ==========================
# 4️⃣ Handlers de Telegram
# ==========================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("👋 ¡Hola! Soy tu bot de emergencias. Envíame un mensaje de voz y te ayudaré a clasificarlo.")


async def manejar_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Maneja audios enviados al bot"""
    try:
        file = await update.message.voice.get_file()

        # Guardar temporalmente el audio
        with tempfile.NamedTemporaryFile(delete=False, suffix=".ogg") as tmp:
            await file.download_to_drive(tmp.name)
            temp_path = tmp.name

        await update.message.reply_text("🎧 Procesando tu mensaje...")

        # Transcripción
        texto = transcribir_audio(temp_path)
        if not texto:
            await update.message.reply_text("⚠️ No se pudo transcribir el audio.")
            return

        await update.message.reply_text(f"🗣️ Texto detectado:\n“{texto}”")

        # Clasificación
        resultado_texto, clase = predecir_emergencia(texto)
        await update.message.reply_text(f"{resultado_texto}")

        print(f"Audio procesado → {texto} → {clase}")

    except Exception as e:
        print(f"⚠️ Error manejando el audio: {e}")
        await update.message.reply_text("❌ Ocurrió un error procesando tu audio.")


async def manejar_texto(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Permite probar el modelo con texto normal"""
    texto = update.message.text
    resultado_texto, clase = predecir_emergencia(texto)
    await update.message.reply_text(f"🗣️ Texto: {texto}\nResultado: {resultado_texto}")
    print(f"Texto procesado → {texto} → {clase}")

# ==========================
# 5️⃣ Main del bot
# ==========================
def main():
    print("🤖 Iniciando bot de Telegram...")
    app = ApplicationBuilder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT, manejar_texto))
    app.add_handler(MessageHandler(filters.VOICE, manejar_audio))

    print("✅ Bot en ejecución. Esperando mensajes...")
    app.run_polling()

if __name__ == "__main__":
    main()