from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from groq import Groq
from gtts import gTTS
import os
from dotenv import load_dotenv
import tempfile

load_dotenv()

app = FastAPI()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

@app.post("/process-audio")
async def process_audio(file: UploadFile = File(...)):
    # Sauvegarder le fichier audio temporairement
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        content = await file.read()
        temp_audio.write(content)
        temp_audio_path = temp_audio.name
    
    # STT avec Groq Whisper
    with open(temp_audio_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3",
            language="fr"
        )
    
    user_text = transcription.text
    
    # IA avec Groq Mistral
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "Tu es un assistant vocal professionnel et amical."},
            {"role": "user", "content": user_text}
        ],
        model="mixtral-8x7b-32768",
    )
    
    ai_response = chat_completion.choices[0].message.content
    
    # TTS avec gTTS
    tts = gTTS(text=ai_response, lang='fr')
    output_path = tempfile.mktemp(suffix=".mp3")
    tts.save(output_path)
    
    # Nettoyer
    os.unlink(temp_audio_path)
    
    return FileResponse(output_path, media_type="audio/mpeg", filename="response.mp3")

@app.get("/")
async def root():
    return {"message": "AI Call Assistant API is running"}
