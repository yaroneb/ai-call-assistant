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

# Stockage des sessions actives
active_sessions: Dict[str, dict] = {}

class AudioBuffer:
    """Buffer pour accumuler l'audio jusqu'à détection de silence"""
    def __init__(self):
        self.chunks = []
        self.silence_duration = 0
        self.max_silence = 1.5  # secondes de silence avant traitement
    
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
    session_id = id(websocket)
    audio_buffer = AudioBuffer()
    
    print(f"📞 Nouvelle connexion: {session_id}")
    
    # Message de bienvenue
    await websocket.send_json({
        "type": "connected",
        "message": "Serveur vocal IA prêt",
        "session_id": str(session_id)
    })
    
    try:
        while True:
            # Recevoir les données
            data = await websocket.receive()
            
            # Gestion des messages texte (JSON)
            if "text" in data:
                message = json.loads(data["text"])
                
                if message.get("type") == "audio_chunk":
                    # Audio reçu en base64
                    audio_data = base64.b64decode(message["data"])
                    audio_buffer.add_chunk(audio_data)
                    
                elif message.get("type") == "audio_end":
                    # L'appelant a fini de parler (VAD côté client)
                    await process_audio(websocket, audio_buffer, session_id)
                    audio_buffer.clear()
            
            # Gestion des messages binaires
            elif "bytes" in data:
                audio_data = data["bytes"]
                audio_buffer.add_chunk(audio_data)
                
                # Simple détection: si le chunk est petit ou silencieux
                # (votre dev WebSocket peut implémenter un meilleur VAD)
                if len(audio_data) < 100:  # Chunk très petit = probablement silence
                    audio_buffer.silence_duration += 0.1
                    
                    if audio_buffer.silence_duration >= audio_buffer.max_silence:
                        # Traiter l'audio accumulé
                        if len(audio_buffer.chunks) > 5:  # Au moins quelques chunks
                            await process_audio(websocket, audio_buffer, session_id)
                        audio_buffer.clear()
                else:
                    audio_buffer.silence_duration = 0
    
    except WebSocketDisconnect:
        print(f"📴 Déconnexion: {session_id}")
        if session_id in active_sessions:
            del active_sessions[session_id]
    except Exception as e:
        print(f"❌ Erreur session {session_id}: {e}")
        await websocket.send_json({
            "type": "error",
            "message": str(e)
        })

async def process_audio(websocket: WebSocket, audio_buffer: AudioBuffer, session_id):
    """Traite l'audio: STT -> IA -> TTS"""
    
    try:
        print(f"🎤 Traitement audio pour session {session_id}")
        
        # Récupérer l'audio accumulé
        audio_data = audio_buffer.get_audio()
        
        # Sauvegarder temporairement en WAV
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            # Créer un fichier WAV valide
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(16000)  # 16kHz (standard téléphonie)
                wav_file.writeframes(audio_data)
            
            temp_path = temp_file.name
        
        # Notifier que le traitement commence
        await websocket.send_json({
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
        
        # Envoyer la transcription
        await websocket.send_json({
            "type": "transcription",
            "text": user_text
        })
        
        # 2. IA avec Groq Mixtral
        await websocket.send_json({
            "type": "processing",
            "message": "Génération de la réponse..."
        })
        
        # Récupérer l'historique de conversation si existe
        conversation_history = active_sessions.get(session_id, {}).get("history", [])
        
        messages = [
            {"role": "system", "content": "Tu es un assistant téléphonique professionnel et amical. Réponds de manière concise et claire."}
        ]
        messages.extend(conversation_history)
        messages.append({"role": "user", "content": user_text})
        
        chat_completion = client.chat.completions.create(
            messages=messages,
            model="llama-3.3-70b-versatile",
        )
        
        ai_response = chat_completion.choices[0].message.content
        print(f"🤖 Réponse IA: {ai_response}")
        
        # Sauvegarder l'historique
        conversation_history.append({"role": "user", "content": user_text})
        conversation_history.append({"role": "assistant", "content": ai_response})
        active_sessions[session_id] = {"history": conversation_history[-10:]}  # Garder les 10 derniers
        
        # Envoyer la réponse texte
        await websocket.send_json({
            "type": "ai_response",
            "text": ai_response
        })
        
        # 3. TTS avec gTTS
        await websocket.send_json({
            "type": "processing",
            "message": "Synthèse vocale..."
        })
        
        tts = gTTS(text=ai_response, lang='fr')
        output_path = tempfile.mktemp(suffix=".mp3")
        tts.save(output_path)
        
        # Lire le fichier audio
        with open(output_path, "rb") as audio_file:
            audio_bytes = audio_file.read()
        
        # Envoyer l'audio en base64
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        await websocket.send_json({
            "type": "audio_response",
            "data": audio_base64,
            "format": "mp3"
        })
        
        print(f"✅ Traitement terminé pour session {session_id}")
        
        # Nettoyer les fichiers temporaires
        os.unlink(temp_path)
        os.unlink(output_path)
        
    except Exception as e:
        print(f"❌ Erreur traitement: {e}")
        await websocket.send_json({
            "type": "error",
            "message": f"Erreur: {str(e)}"
        })

@app.get("/")
async def root():
    return {
        "service": "AI Telephony Server",
        "status": "running",
        "websocket_endpoint": "/ws/call",
        "features": ["STT", "AI", "TTS", "VAD"]
    }

@app.get("/health")
async def health():
    return {"status": "healthy", "active_sessions": len(active_sessions)}
