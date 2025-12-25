from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from groq import Groq
from gtts import gTTS
import os
from dotenv import load_dotenv
import tempfile
import base64
import json
import asyncio
from typing import Dict
import io
import wave

load_dotenv()

app = FastAPI()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

active_sessions: Dict[str, dict] = {}

class AudioBuffer:
    def __init__(self):
        self.chunks = []
        self.silence_duration = 0
        self.max_silence = 1.5

    def add_chunk(self, audio_data):
        self.chunks.append(audio_data)

    def clear(self):
        self.chunks = []
        self.silence_duration = 0

    def get_audio(self):
        return b''.join(self.chunks)

@app.websocket("/ws/call")
async def websocket_call(websocket: WebSocket):
    await websocket.accept()
    session_id = str(id(websocket))
    audio_buffer = AudioBuffer()
    active_sessions[session_id] = {"status": "connected"}

    print(f"📞 Nouvelle connexion: {session_id}")

    try:
        await websocket.send_json({
            "type": "connected",
            "message": "Serveur vocal IA prêt",
            "session_id": session_id
        })

        while True:
            # On attend les données du navigateur
            data = await websocket.receive()

            # 1. Gestion des messages texte (JSON)
            if "text" in data:
                message = json.loads(data["text"])
                
                # HEARTBEAT : Empêche Render de couper la connexion
                if message.get("type") == "ping":
                    continue

                if message.get("type") == "audio_chunk":
                    audio_data = base64.b64decode(message["data"])
                    audio_buffer.add_chunk(audio_data)

                elif message.get("type") == "audio_end":
                    await process_audio(websocket, audio_buffer, session_id)
                    audio_buffer.clear()

            # 2. Gestion des messages binaires
            elif "bytes" in data:
                audio_data = data["bytes"]
                audio_buffer.add_chunk(audio_data)

                if len(audio_data) < 100:
                    audio_buffer.silence_duration += 0.1
                    if audio_buffer.silence_duration >= audio_buffer.max_silence:
                        if len(audio_buffer.chunks) > 5:
                            await process_audio(websocket, audio_buffer, session_id)
                        audio_buffer.clear()
                else:
                    audio_buffer.silence_duration = 0

    except (WebSocketDisconnect, RuntimeError) as e:
        # On capture WebSocketDisconnect et RuntimeError (message disconnect déjà reçu)
        print(f"📴 Déconnexion session {session_id}")
    except Exception as e:
        print(f"❌ Erreur inattendue session {session_id}: {e}")
    finally:
        # Nettoyage propre
        if session_id in active_sessions:
            del active_sessions[session_id]
        print(f"🧹 Session {session_id} terminée.")

async def safe_send_json(websocket: WebSocket, data: dict):
    """Envoie un JSON seulement si la connexion est encore ouverte"""
    try:
        await websocket.send_json(data)
    except:
        pass # La connexion est déjà fermée, on ignore

async def process_audio(websocket: WebSocket, audio_buffer: AudioBuffer, session_id):
    try:
        audio_data = audio_buffer.get_audio()
        if not audio_data:
            return

        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as temp_file:
            temp_file.write(audio_data)
            temp_path = temp_file.name
        
        await safe_send_json(websocket, {
            "type": "processing",
            "message": "Transcription en cours..."
        })
        
        # 1. STT avec Groq Whisper
        with open(temp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=audio_file,
                model="whisper-large-v3",
                language="fr"
            )

        user_text = transcription.text
        print(f"📝 Transcription: {user_text}")
        
        await safe_send_json(websocket, {
            "type": "transcription",
            "text": user_text
        })
        
        # Supprimer le fichier temporaire
        os.unlink(temp_path)

    except Exception as e:
        print(f"❌ Erreur process_audio: {e}")
        await safe_send_json(websocket, {"type": "error", "message": str(e)})

@app.get("/")
async def root():
    return {"status": "running", "service": "AI Telephony"}

@app.get("/health")
async def health():
    return {"status": "healthy", "active_sessions": len(active_sessions)}
