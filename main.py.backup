from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from gtts import gTTS
import os
from dotenv import load_dotenv
import tempfile

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

@app.get("/")
async def root():
    return FileResponse("index.html")

@app.post("/process-audio")
async def process_audio(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        content = await file.read()
        temp_audio.write(content)
        temp_audio_path = temp_audio.name
    
    with open(temp_audio_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3",
            language="fr"
        )
    
    user_text = transcription.text
    
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "Tu es un assistant vocal professionnel et amical."},
            {"role": "user", "content": user_text}
        ],
        model="mixtral-8x7b-32768",
    )
    
    ai_response = chat_completion.choices[0].message.content
    
    tts = gTTS(text=ai_response, lang='fr')
    output_path = tempfile.mktemp(suffix=".mp3")
    tts.save(output_path)
    
    os.unlink(temp_audio_path)
    
    return FileResponse(output_path, media_type="audio/mpeg", filename="response.mp3")
