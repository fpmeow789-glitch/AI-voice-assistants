

"""
===================================================================
ADVANCED AI VOICE ASSISTANT - STREAMLIT + EDGE-TTS
===================================================================
Updates:
1. Removed Wake Word feature to prevent text translation blockages.
2. Added True Male / Female Neural voice toggle options.
3. Expanded language registry to fully support Marathi (मराठी).
4. Automatic clean-up of temporary playback files.
===================================================================
"""

import os
import asyncio
import speech_recognition as sr
import edge_tts
import streamlit as st
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load configurations
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)
else:
    client = None

# Initialize state management variables
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "latest_audio" not in st.session_state:
    st.session_state.latest_audio = None

# -----------------------------------------------------------------
# DATA CORE UTILITIES
# -----------------------------------------------------------------

def record_and_transcribe(lang_code):
    """Captures microphone input and transcribes based on target language."""
    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True

    try:
        with sr.Microphone() as source:
            st.info("🎤 Listening... Speak clearly into your microphone now.")
            recognizer.adjust_for_ambient_noise(source, duration=0.8)
            audio_data = recognizer.listen(source, timeout=5, phrase_time_limit=12)
            st.success("Processing your voice...")
        
        # Recognize using the specific language code (e.g., mr-IN, hi-IN)
        text_output = recognizer.recognize_google(audio_data, language=lang_code)
        return text_output
    except sr.UnknownValueError:
        st.warning("🤫 Could not hear or understand the speech clearly. Please try again.")
    except Exception as e:
        st.error(f"🔌 Hardware/Connection Error: {e}")
    return None


def generate_response(user_text, system_instruction):
    """Sends prompt strings to gemini-3.1-flash-lite model via the official SDK."""
    if not client:
        st.error("🔑 API Key Missing! Check your configuration details.")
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
        filename = "response.mp3"
        
        # Clean markdown formatting characters so Edge-TTS receives raw text
        clean_text = ai_text.replace("**", "").replace("*", "").replace("`", "").strip()
        
        # Guard against completely empty messages
        if not clean_text:
            clean_text = "I am processing your request."
            
        communicate = edge_tts.Communicate(clean_text, voice_name)
        await communicate.save(filename)
        return filename
    except Exception as e:
        st.error(f"🔊 Voice Synthesis Error: {e}")
        return None


def export_chat_logs():
    """Compiles chat list records into a string format for text export downloads."""
    log_dump = "=== AI VOICE ASSISTANT CONVERSATION LOGS ===\n\n"
    for idx, chat in enumerate(reversed(st.session_state.chat_history)):
        log_dump += f"[{idx+1}] User: {chat['user']}\nAI: {chat['ai']}\n\n"
    return log_dump

# -----------------------------------------------------------------
# GRAPHICAL WEB APPLICATION USER INTERFACE
# -----------------------------------------------------------------

st.set_page_config(page_title="AI Voice Assistant", page_icon="🎙️", layout="wide")

# Mappings for Languages and Neural Male/Female Voices
# Format: { DisplayName: (STT_Code, Male_Voice, Female_Voice) }
# Mappings for Languages and Neural Male/Female Voices
# Format: { DisplayName: (STT_Code, Male_Voice, Female_Voice) }
VOICE_REGISTRY = {
    "English (US)": ("en-US", "en-US-BrianNeural", "en-US-EmmaNeural"),
    "Hindi (हिन्दी)": ("hi-IN", "hi-IN-MadhurNeural", "hi-IN-SwaraNeural"), # Fixed typos here!
    "Marathi (मराठी)": ("mr-IN", "mr-IN-ManoharNeural", "mr-IN-AarohiNeural"),
    "Spanish (Español)": ("es-ES", "es-ES-AlvaroNeural", "es-ES-ElviraNeural"),
    "French (Français)": ("fr-FR", "fr-FR-RemyNeural", "fr-FR-DeniseNeural")
}

# --- SIDEBAR CONTROL DRAWER ---
with st.sidebar:
    st.header("⚙️ Settings Panel")
    
    # 1. Select Language
    selected_lang = st.selectbox("🌐 Select Language", list(VOICE_REGISTRY.keys()))
    lang_code, male_voice, female_voice = VOICE_REGISTRY[selected_lang]
    
    # 2. Select Voice Gender
    st.subheader("👤 Voice Persona")
    gender_selection = st.radio("Select Assistant Voice Gender:", ["Female 👩", "Male 👨"])
    chosen_voice = male_voice if "Male" in gender_selection else female_voice
    
    st.write("---")
    
    # 3. Export Data Options
    st.subheader("💾 File Operations")
    if st.session_state.chat_history:
        st.download_button(
            label="Download Chat Logs (.txt)",
            data=export_chat_logs(),
            file_name="voice_assistant_history.txt",
            mime="text/plain"
        )
        
    if st.button("🗑️ Clear App Memory", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.latest_audio = None
        if os.path.exists("response.mp3"):
            os.remove("response.mp3")
        st.rerun()

# --- MAIN WORKSPACE UI ---
st.title("🎙️ Advanced AI Voice Assistant")
st.write(f"Status: Ready to chat in **{selected_lang}** using a **{gender_selection}** voice.")

col1, col2 = st.columns([2, 3])

with col1:
    st.write("### 🎛️ Interaction Hub")
    start_button = st.button("🔴 Start Recording", use_container_width=True, type="primary")
    
    if start_button:
        user_speech = record_and_transcribe(lang_code)
        
        if user_speech:
            st.markdown(f"**You said:** *\"{user_speech}\"*")
            
            # Formulate instructions for the model based on language selected
            system_instruction = (
                f"You are a helpful, vocal conversational AI assistant. You must respond fluently and natively in the language matching code: {lang_code}. "
                "Keep answers highly concise (1-2 sentences maximum) as your response will be translated into audio speech."
            )
            
            with st.spinner("Gemini is thinking..."):
                ai_reply = generate_response(user_speech, system_instruction)
            
            if ai_reply:
                with st.spinner("Generating beautiful neural voice response..."):
                    # Safe thread-isolated event loop to protect Streamlit from runtime crashes
                    try:
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        audio_path = loop.run_until_complete(text_to_speech_edge(ai_reply, chosen_voice))
                    finally:
                        loop.close()
                
                st.session_state.latest_audio = audio_path
                st.session_state.chat_history.insert(0, {"user": user_speech, "ai": ai_reply})

    # Output Audio Player Setup
    if st.session_state.latest_audio and os.path.exists(st.session_state.latest_audio):
        st.write("### 🔊 Listen to AI Response:")
        st.audio(st.session_state.latest_audio, format="audio/mp3", autoplay=True)

with col2:
    st.write("### 💬 Conversation Logs")
    if not st.session_state.chat_history:
        st.info("No messages yet. Press 'Start Recording' to begin your conversation.")
    else:
        for chat in st.session_state.chat_history:
            st.chat_message("user").write(chat["user"])
            st.chat_message("assistant").write(chat["ai"])
