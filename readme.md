# 🚨 Bot de Emergencias con Telegram, Whisper y CNN

Este proyecto implementa un **bot de emergencias en Telegram** capaz de **recibir mensajes de voz o texto**, **transcribirlos con Whisper (OpenAI)** y **clasificarlos mediante una red neuronal CNN** para determinar qué servicio de emergencia se requiere:

- 🚑 **Ambulancia**
- 🚒 **Bomberos**
- 🚓 **Policía**
- 🚦 **Tránsito**
- ✅ **Ninguno**

---

## 🧠 Descripción general

El proyecto combina procesamiento de audio, PLN y Deep Learning para construir un flujo inteligente de clasificación de emergencias.

**Pipeline general:**

1. El usuario envía un **mensaje de voz o texto** al bot de Telegram.  
2. Si es voz, se transcribe con el modelo **Whisper-1 (OpenAI API)**.  
3. El texto resultante se procesa y se evalúa con una **CNN entrenada en un dataset sintético** de 1 470 ejemplos.  
4. El modelo predice la categoría más probable y devuelve una respuesta personalizada en Telegram.

---

## 🧩 Arquitectura del proyecto

```

proyecto_telegram_emergencias/
│
├── dataset.csv                    # Dataset balanceado de 1.4k frases augmentadas
│
├── model/                    # Modelo entrenado
│   ├── model_emergencias.h5
│   ├── tokenizer.pkl
│
├── utils/                         # Scripts utilitarios
│   ├── preprocesamiento.py
│   ├── entrenamiento_cnn.ipynb
│   ├── generar_dataset_final.py
│
├── bot/                           # Lógica del bot de Telegram
│   ├── bot_telegram.py
│
├── .env                           # Variables de entorno (API Keys)
├── requirements.txt               # Dependencias del proyecto
└── README.md

````

---

## ⚙️ Instalación y configuración

### 1️⃣ Clonar el repositorio
```bash
git clone https://github.com/<tu_usuario>/bot-telegram-emergencias.git
cd bot-telegram-emergencias
````

### 2️⃣ Crear entorno virtual

```bash
python -m venv .venv
.\.venv\Scripts\activate   # En Windows
source .venv/bin/activate  # En Linux/Mac
```

### 3️⃣ Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4️⃣ Configurar variables de entorno

Crea un archivo `.env` en la raíz con el siguiente contenido:

```env
# OpenAI API
OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxxxxxxxxx

# Telegram Bot
TELEGRAM_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

> ⚠️ Asegúrate de usar una API key activa (plan Pay-as-you-go o institucional) y un token válido de @BotFather.

---

## 🤖 Ejecución del bot

Una vez configurado el entorno y las llaves:

```bash
python bot/bot_telegram.py
```

Luego abre Telegram y envía un mensaje o audio a tu bot.
El bot responderá con la categoría detectada (ej. “🚑 Ambulancia necesaria”).

---

## 🧠 Entrenamiento del modelo CNN

El modelo se entrena en el notebook `utils/entrenamiento_cnn.ipynb` con un dataset balanceado generado mediante **data augmentation moderado** (sinónimos, reformulaciones, errores leves).

### Arquitectura

* **Capa de embedding**
* **Conv1D + BatchNorm + Dropout**
* **Capa densa de salida con softmax**

Para reentrenar:

```bash
jupyter notebook utils/entrenamiento_cnn.ipynb
```

El modelo resultante se guarda en `modelo_cnn/model.h5`.

---

## 📦 Dataset

El dataset (`dataset.csv`) contiene 1 470 registros balanceados:

| Columna    | Descripción                       |
| ---------- | --------------------------------- |
| `id`       | Identificador único               |
| `texto`    | Frase o descripción del incidente |
| `etiqueta` | Categoría de emergencia           |
| `origen`   | Fuente del dato (simulado)        |
| `longitud` | Cantidad de palabras              |

Ejemplo:

```csv
id,texto,etiqueta,origen,longitud
1,Hay una persona inconsciente en el parque,ambulancia,simulado,7
2,Se incendió una casa en el barrio norte,bomberos,simulado,8
```

---

## 🧩 Dependencias principales

| Librería                | Uso                              |
| ----------------------- | -------------------------------- |
| **tensorflow / keras**  | Entrenamiento y predicción CNN   |
| **python-telegram-bot** | Comunicación con Telegram        |
| **openai**              | Transcripción de voz con Whisper |
| **numpy / pandas**      | Procesamiento de datos           |
| **python-dotenv**       | Carga de variables de entorno    |

---

## 🧪 Ejemplo de uso

**Usuario (audio):**

> “Acabo de ver un accidente con una moto y hay un herido.”

**Bot (respuesta):**

> 🚑 *Parece una emergencia médica. Enviando ambulancia.*

---

## ⚠️ Recomendaciones de uso

* **Evita audios largos** (más de 15 s) para reducir costo y latencia.
* **Whisper-1** cuesta ≈ $0.006 por minuto de audio.
* Puedes ajustar la sensibilidad del modelo entrenando con más ejemplos reales.

---

## 🧑‍💻 Autor

Proyecto académico desarrollado por **Miguel Angel Mosquera Grisales**
Estudiante de Ingeniería de Sistemas – Universidad Cátolica de Oriente
---

## 📜 Licencia

Este proyecto se distribuye bajo la licencia **MIT**.
Libre uso con fines educativos y de investigación.

---
