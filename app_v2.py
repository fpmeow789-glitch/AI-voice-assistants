"""
===================================================================
ADVANCED AI VOICE ASSISTANT - STREAMLIT + EDGE-TTS
===================================================================
Updates:
1. Removed Wake Word feature to prevent text translation blockages.
2. Added True Male / Female Neural voice toggle options.
3. Expanded language registry to fully support Marathi (मराठी).
4. Switched to browser-based st.audio_input() for cloud compatibility.
5. Safe temporary audio file handling per response.
===================================================================
"""

import asyncio
import io
import os
import tempfile
import edge_tts
import speech_recognition as sr
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load configurations
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", None)

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# Initialize state management variables
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "latest_audio" not in st.session_state:
    st.session_state.latest_audio = None
if "last_processed_audio_digest" not in st.session_state:
    st.session_state.last_processed_audio_digest = None


def cleanup_audio_file(path):
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


# -----------------------------------------------------------------
# DATA CORE UTILITIES
# -----------------------------------------------------------------

def transcribe_audio_bytes(audio_bytes, lang_code):
    """Transcribes browser-recorded WAV bytes using SpeechRecognition."""
    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True

    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data, language=lang_code)
    except sr.UnknownValueError:
        st.warning("🤫 Could not hear or understand the speech clearly. Please try again.")
    except Exception as e:
        st.error(f"🔌 Transcription Error: {e}")
    return None


def generate_response(user_text, system_instruction):
    """Sends prompt strings to gemini-3.1-flash-lite model via the official SDK."""
    if not client:
        st.error("🔑 API Key Missing! Add GEMINI_API_KEY to .env or Streamlit Secrets.")
        return None
    try:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=user_text,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.6,
            ),
        )
        return response.text
    except Exception as e:
        st.error(f"🤖 Gemini API Error: {e}")
        return None


async def text_to_speech_edge(ai_text, voice_name):
    """Generates fluid, premium neural text-to-speech using edge-tts."""
    try:
        clean_text = (
            ai_text.replace("**", "")
            .replace("*", "")
            .replace("`", "")
            .strip()
        )
        if not clean_text:
            clean_text = "I am processing your request."

        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tmp_path = tmp_file.name
        tmp_file.close()

        communicate = edge_tts.Communicate(clean_text, voice_name)
        await communicate.save(tmp_path)
        return tmp_path
    except Exception as e:
        st.error(f"🔊 Voice Synthesis Error: {e}")
        return None


def run_async(coro):
    """Runs an async coroutine safely inside Streamlit."""
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def export_chat_logs():
    """Compiles chat list records into a string format for text export downloads."""
    log_dump = "=== AI VOICE ASSISTANT CONVERSATION LOGS ===\n\n"
    for idx, chat in enumerate(reversed(st.session_state.chat_history)):
        log_dump += f"[{idx + 1}] User: {chat['user']}\nAI: {chat['ai']}\n\n"
    return log_dump


def handle_turn(user_text, lang_code, chosen_voice):
    """Runs Gemini + Edge-TTS for a user turn and updates session state."""
    system_instruction = (
        f"You are a helpful, vocal conversational AI assistant. You must respond fluently "
        f"and natively in the language matching code: {lang_code}. "
        "Keep answers highly concise (1-2 sentences maximum) as your response will be "
        "translated into audio speech."
    )

    with st.spinner("Gemini is thinking..."):
        ai_reply = generate_response(user_text, system_instruction)

    if not ai_reply:
        return

    with st.spinner("Generating neural voice response..."):
        audio_path = run_async(text_to_speech_edge(ai_reply, chosen_voice))

    if audio_path:
        cleanup_audio_file(st.session_state.latest_audio)
        st.session_state.latest_audio = audio_path

    st.session_state.chat_history.insert(0, {"user": user_text, "ai": ai_reply})


# -----------------------------------------------------------------
# GRAPHICAL WEB APPLICATION USER INTERFACE
# -----------------------------------------------------------------

st.set_page_config(page_title="AI Voice Assistant", page_icon="🎙️", layout="wide")

# Format: { DisplayName: (STT_Code, Male_Voice, Female_Voice) }
VOICE_REGISTRY = {
    "English (US)": ("en-US", "en-US-BrianNeural", "en-US-EmmaNeural"),
    "Hindi (हिन्दी)": ("hi-IN", "hi-IN-MadhurNeural", "hi-IN-SwaraNeural"),
    "Marathi (मराठी)": ("mr-IN", "mr-IN-ManoharNeural", "mr-IN-AarohiNeural"),
    "Spanish (Español)": ("es-ES", "es-ES-AlvaroNeural", "es-ES-ElviraNeural"),
    "French (Français)": ("fr-FR", "fr-FR-RemyNeural", "fr-FR-DeniseNeural"),
}

# --- SIDEBAR CONTROL DRAWER ---
with st.sidebar:
    st.header("⚙️ Settings Panel")

    selected_lang = st.selectbox("🌐 Select Language", list(VOICE_REGISTRY.keys()))
    lang_code, male_voice, female_voice = VOICE_REGISTRY[selected_lang]

    st.subheader("👤 Voice Persona")
    gender_selection = st.radio("Select Assistant Voice Gender:", ["Female 👩", "Male 👨"])
    chosen_voice = male_voice if "Male" in gender_selection else female_voice

    st.write("---")

    st.subheader("💾 File Operations")
    if st.session_state.chat_history:
        st.download_button(
            label="Download Chat Logs (.txt)",
            data=export_chat_logs(),
            file_name="voice_assistant_history.txt",
            mime="text/plain",
            use_container_width=True,
        )

    if st.button("🗑️ Clear App Memory", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.last_processed_audio_digest = None
        cleanup_audio_file(st.session_state.latest_audio)
        st.session_state.latest_audio = None
        st.rerun()

# --- MAIN WORKSPACE UI ---
st.title("🎙️ Advanced AI Voice Assistant")
st.write(f"Status: Ready to chat in **{selected_lang}** using a **{gender_selection}** voice.")

col1, col2 = st.columns([2, 3])

with col1:
    st.write("### 🎛️ Interaction Hub")
    recorded_audio = st.audio_input("Record your voice message")

    if recorded_audio is not None:
        audio_bytes = recorded_audio.getvalue()
        audio_digest = hash(audio_bytes)

        if audio_digest != st.session_state.last_processed_audio_digest:
            st.session_state.last_processed_audio_digest = audio_digest
            user_speech = transcribe_audio_bytes(audio_bytes, lang_code)
            if user_speech:
                handle_turn(user_speech, lang_code, chosen_voice)

    typed_prompt = st.chat_input("Or type a message instead...")
    if typed_prompt:
        handle_turn(typed_prompt, lang_code, chosen_voice)

    if st.session_state.latest_audio and os.path.exists(st.session_state.latest_audio):
        st.write("### 🔊 Listen to AI Response:")
        st.audio(st.session_state.latest_audio, format="audio/mp3", autoplay=True)

with col2:
    st.write("### 💬 Conversation Logs")
    if not st.session_state.chat_history:
        st.info("No messages yet. Record audio or type a message to begin.")
    else:
        for chat in st.session_state.chat_history:
            st.chat_message("user").write(chat["user"])
            st.chat_message("assistant").write(chat["ai"])
