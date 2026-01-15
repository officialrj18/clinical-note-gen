"""
Streamlit Web Application for AI-Powered Clinical Note Generation
"""

import streamlit as st
import time
import os
import sys
from datetime import datetime
import tempfile

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# --- MONKEY PATCH FOR TORCH METADATA & COMPATIBILITY ---
try:
    import torch
    import importlib.metadata
    
    # Patch 1: Fix missing metadata
    _original_version = importlib.metadata.version
    
    def _patched_version(package_name):
        if package_name == 'torch':
            try:
                v = _original_version(package_name)
                if v is None: return torch.__version__
                return v
            except: return torch.__version__
        return _original_version(package_name)
        
    importlib.metadata.version = _patched_version

    # Patch 2: Fix for transformers compatibility with torch>=2.6
    import torch.utils._pytree
    if not hasattr(torch.utils._pytree, 'register_pytree_node'):
        def _register_pytree_node(cls, flatten_fn, unflatten_fn, serialized_type_name=None): pass
        torch.utils._pytree.register_pytree_node = _register_pytree_node
except ImportError:
    pass
# -------------------------------------------------------

from models.summarizer import MedicalSummarizer
from models.ner import MedicalNER
from models.asr import MedicalASR
from utils.soap_formatter import SOAPFormatter
from utils.pdf_generator import PDFGenerator


# --- Page Configuration ---

st.set_page_config(
    page_title="AI-Powered Clinical Note Generation",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Professional Medical Styling (Blue/Teal Theme + Glassmorphism)
st.markdown("""
<style>
    /* Global Fonts & Reset */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main Container Background */
    .reportview-container {
        background: #f8f9fa;
    }
    
    /* Header (Hero Section) */
    .hero-container {
        background: linear-gradient(135deg, #0e4d92 0%, #20b2aa 100%);
        padding: 25px 20px;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .hero-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
        margin-top: 10px;
        font-weight: 300;
    }

    /* Input Panel (Left Side) */
    .input-panel {
        background: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        height: 100%;
    }

    /* SOAP Output Panel (Right Side) */
    .soap-panel {
        background: #f8fbff;
        padding: 25px;
        border-radius: 12px;
        border-left: 5px solid #0e4d92;
        box-shadow: 0 4px 12px rgba(14, 77, 146, 0.08);
    }
    
    .soap-header {
        color: #0e4d92;
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 20px;
        border-bottom: 2px solid #e1e8f0;
        padding-bottom: 10px;
    }

    /* Section Headers */
    .section-label {
        color: #555;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
        margin-top: 15px;
        margin-bottom: 5px;
    }

    /* Entity Tags (Pills) */
    .entity-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
        margin: 3px;
        color: white;
    }
    .pill-disease { background-color: #ef4444; } /* Red */
    .pill-medication { background-color: #10b981; } /* Emerald */
    .pill-symptom { background-color: #f59e0b; } /* Amber */
    .pill-default { background-color: #6b7280; } /* Gray */

    /* Tab Styling Override */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 8px;
        color: #6b7280;
        border: 1px solid transparent;
    }
    .stTabs [aria-selected="true"] {
        background-color: #eef6ff;
        color: #0e4d92;
        font-weight: 600;
        border: 1px solid #dbeafe;
    }

    /* Primary Button */
    .stButton button {
        background: linear-gradient(90deg, #0e4d92 0%, #2b6cb0 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(14, 77, 146, 0.2);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SESSION STATE & MODEL LOADING
# ============================================================================

@st.cache_resource
def load_models():
    """Load all ML models (Cached)."""
    with st.spinner("Initializing AI Models... (First run may take a minute)"):
        summarizer = MedicalSummarizer()
        ner = MedicalNER()
        asr = MedicalASR()
        formatter = SOAPFormatter()
        pdf_gen = PDFGenerator()
    return summarizer, ner, asr, formatter, pdf_gen

# Load models at startup
try:
    summarizer, ner, asr, formatter, pdf_gen = load_models()
except Exception as e:
    st.error(f"Critical Error Loading Models: {e}")
    st.stop()

# Initialize session state for data persistence
if 'clinical_text' not in st.session_state: st.session_state.clinical_text = ""
if 'soap_note' not in st.session_state: st.session_state.soap_note = None
if 'entities' not in st.session_state: st.session_state.entities = None
if 'summary' not in st.session_state: st.session_state.summary = None
if 'audio_processed' not in st.session_state: st.session_state.audio_processed = False


# ============================================================================
# MAIN UI LAYOUT
# ============================================================================

def main():
    # Hero Header
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">🩺 AI-Powered Clinical Note Generation</div>
        <div class="hero-subtitle">A Clinical Automated SOAP Note Generation System</div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar with Model Status
    render_sidebar()

    # Main Split View (Left: Input, Right: Output)
    col_left, col_right = st.columns([0.45, 0.55], gap="large")

    with col_left:
        render_input_panel()

    with col_right:
        render_output_panel()


# ============================================================================
# LEFT PANEL: INPUT & PROCESSING
# ============================================================================

def render_input_panel():
    with st.container(border=True):
        st.markdown("### 📥 Input Source")
        
        # Patient Details Form
        with st.expander("👤 Patient Details (Optional)", expanded=True):
            c1, c2 = st.columns(2)
            p_name = c1.text_input("Name", placeholder="John Doe")
            p_age = c2.text_input("Age/Gender", placeholder="45 M")
            p_id = c1.text_input("Patient ID", placeholder="MR-12345")
            p_date = c2.date_input("Date", value=datetime.now())
            
            # Store in session state for PDF generation
            st.session_state.patient_info = {
                "name": p_name if p_name else "Unknown Patient",
                "id": p_id if p_id else f"MR-{int(time.time())}",
                "date": p_date.strftime("%Y-%m-%d"),
                "age": p_age
            }

        # 3-Mode Input Tabs
        input_mode = st.tabs(["✍️ Type Text", "🎙️ Record Audio", "📂 Upload Audio"])
        
        # --- Mode 1: Text Input ---
        with input_mode[0]:
            st.session_state.clinical_text = st.text_area(
                "Doctor's Notes / Dictation Transcript",
                value=st.session_state.clinical_text,
                height=300,
                placeholder="Example: 24-year-old female presents with severe sore throat and fever for 3 days...",
                help="Type or paste the raw clinical notes here."
            )
            if st.button("✨ Generate SOAP Note", key="btn_text", use_container_width=True):
                process_input(st.session_state.clinical_text, is_audio=False)

        # --- Mode 2: Live Recording (Native Streamlit) ---
        with input_mode[1]:
            st.info("🎙️ Speak clearly into your microphone.")
            audio_value = st.audio_input("Record Dictation")
            
            if audio_value:
                st.audio(audio_value)
                if st.button("⚡ Transcribe & Generate", key="btn_mic", use_container_width=True):
                    # Save temp file for processing
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                        tmp_file.write(audio_value.read())
                        tmp_path = tmp_file.name
                    process_audio(tmp_path)

        # --- Mode 3: File Upload ---
        with input_mode[2]:
            uploaded_file = st.file_uploader("Upload Audio (MP3, WAV)", type=['wav', 'mp3', 'flac', 'ogg'])
            if uploaded_file:
                st.audio(uploaded_file)
                if st.button("⚡ Transcribe & Generate", key="btn_upload", use_container_width=True):
                     with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_path = tmp_file.name
                     process_audio(tmp_path)
    
        # Entity Visualizer (Bottom Left)
        if st.session_state.entities:
            st.markdown("---")
            st.markdown("### 🧬 Detected Entities")
            display_entities_visual(st.session_state.entities)


# ============================================================================
# RIGHT PANEL: SOAP OUTPUT
# ============================================================================

def render_output_panel():
    if not st.session_state.soap_note:
        # Empty State
        st.markdown("""
        <div class="soap-panel" style="text-align: center; color: #888; padding: 50px;">
            <h2>📄 SOAP Note Preview</h2>
            <p>Waiting for input...</p>
            <p style="font-size: 3rem; margin-top: 20px; opacity: 0.3;">📋</p>
            <p style="font-size: 0.9rem; margin-top: 20px;">
                Enter text or record audio on the left side<br>to generate a professional SOAP note.
            </p>
        </div>
        """, unsafe_allow_html=True)
        return

    # Active State
    # Build the complete HTML to avoid Streamlit/Browser auto-closing tags on partial markdowns
    html_content = '<div class="soap-panel">'
    html_content += '<div class="soap-header">📄 Generated SOAP Note</div>'
    
    soap = st.session_state.soap_note
    
    # Helper to generate section HTML
    def get_section_html(title, content, color):
        if content:
            # Render HTML block with consistent medical typography
            return f"""<div style="background:{color}; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #0e4d92; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">
<h4 style="color:#0e4d92; margin:0 0 8px 0; font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; font-weight: 600;">{title}</h4>
<hr style="margin:0 0 10px 0; border:0; border-top:1px solid rgba(14, 77, 146, 0.15);">
<div style="color:#2c3e50; white-space: pre-wrap; font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; font-size: 0.95em; line-height: 1.4;">{content.strip()}</div>
</div>"""
        return ""

    html_content += get_section_html("S - SUBJECTIVE", soap.get('S'), "#eef6ff")  # Light Blue
    html_content += get_section_html("O - OBJECTIVE", soap.get('O'), "#f0f9ff")   # Sky Blue (Very subtle difference)
    html_content += get_section_html("A - ASSESSMENT", soap.get('A'), "#f8fafc")  # Slate 50 (Cool Gray)
    html_content += get_section_html("P - PLAN", soap.get('P'), "#f1f5f9")        # Slate 100 (Slightly darker Gray)
    
    html_content += '</div>'
    
    st.markdown(html_content, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Action Buttons
    col1, col2 = st.columns(2)
    with col1:
        # PDF Generation (Gated to prevent auto-creation)
        if "pdf_file" not in st.session_state:
            st.session_state.pdf_file = None
            
        if st.button("📄 Prepare PDF", key="btn_prepare_pdf", use_container_width=True):
             try:
                patient_info = st.session_state.get('patient_info', {
                    "name": "Unknown Patient",
                    "id": f"MR-{int(time.time())}",
                    "date": datetime.now().strftime("%Y-%m-%d")
                })
                # Generate
                pdf_path = pdf_gen.generate_soap_pdf(soap, patient_info)
                # Read into memory
                with open(pdf_path, "rb") as f:
                    st.session_state.pdf_file = f.read()
                st.session_state.pdf_name = os.path.basename(pdf_path)
                st.rerun()
             except Exception as e:
                st.error(f"PDF Error: {e}")

        # Show Download Button if ready
        if st.session_state.pdf_file:
            st.download_button(
                label="📥 Download PDF",
                data=st.session_state.pdf_file,
                file_name=st.session_state.pdf_name,
                mime="application/pdf",
                use_container_width=True
            )


    with col2:
        if st.button("🔄 Start New Note", use_container_width=True):
            clear_session()
            st.rerun()


# ============================================================================
# PROCESSING LOGIC
# ============================================================================

def render_sidebar():
    """Render the sidebar with system status."""
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/medical-doctor.png", width=60)
        st.markdown("## System Status")
        
        # Model Status
        st.markdown("### 🧠 AI Models")
        st.success("**NER Engine**: `scispaCy (Standard)`")
        st.success("**Summarizer**: `Falconsai T5`")
        st.success("**ASR Engine**: `OpenAI Whisper (Base)`")
        
        st.markdown("---")
        
        # About
        st.markdown("### ℹ️ About")
        st.info(
            "**AI-Powered Clinical Note Generation**\n"
            "v0.1 - beta edition\n\n"
            "Generates SOAP notes from dictation "
            "using local AI models only. "
            "No data leaves this machine."
        )


def process_input(text, is_audio=False):
    """Main processing pipeline for Text."""
    if not text or len(text) < 10:
        st.warning("⚠️ Input text is too short.")
        return

    with st.spinner("🤖 AI processing in progress..."):
        # 1. Summarize
        summary = summarizer.summarize_generative(text)
        
        # 2. Extract Entities (From FULL text, not summary)
        entities = ner.extract_entities(text)
        
        # 3. Format SOAP
        # Parse vitals/findings for Objective
        # (This logic is simplified, real logic in SOAPFormatter uses regex)
        subjective = summary
        objective_raw = {
            'vitals': {}, 
            'findings': entities.get('SYMPTOM', []) + entities.get('LAB_VALUE', [])
        }
        
        soap_note = formatter.format_soap_note(subjective, objective_raw, entities)
        
        # Update State
        st.session_state.soap_note = soap_note
        st.session_state.entities = entities
        st.session_state.summary = summary
        
        if not is_audio: # Don't overwrite if audio transcription set it
            st.session_state.clinical_text = text


def process_audio(audio_path):
    """Main processing pipeline for Audio."""
    
    # Progress Bar Container
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    def update_progress(percent, msg):
        progress_bar.progress(percent)
        status_text.text(f"⏳ {msg}")
    
    try:
        status_text.text("🎧 Initializing Whisper model...")
        transcript = asr.transcribe_audio(audio_path, progress_callback=update_progress)
        
        # Clear progress UI on completion
        progress_bar.empty()
        status_text.empty()
        
        if "ERROR" in transcript:
            st.error(transcript)
            return

        st.success("✅ Transcription Complete!")
        st.session_state.clinical_text = transcript # Show transcript in text box
        
        # Continue to text processing
        process_input(transcript, is_audio=True)
        
    except Exception as e:
        progress_bar.empty()
        status_text.empty()
        st.error(f"Processing Error: {str(e)}")


def display_entities_visual(entities):
    """Render colorful pills for found entities."""
    for label, items in entities.items():
        if not items: continue
        
        # Get color class
        color_class = "pill-default"
        if label == "DISEASE": color_class = "pill-disease"
        elif label == "MEDICATION": color_class = "pill-medication"
        elif label == "SYMPTOM": color_class = "pill-symptom"
        
        st.markdown(f"<div class='section-label'>{label}</div>", unsafe_allow_html=True)
        
        html = ""
        for item in items:
            html += f"<span class='entity-pill {color_class}'>{item}</span>"
        st.markdown(html, unsafe_allow_html=True)


def clear_session():
    """Reset session state."""
    st.session_state.soap_note = None
    st.session_state.entities = None
    st.session_state.summary = None
    st.session_state.clinical_text = ""
    st.session_state.audio_processed = False


if __name__ == "__main__":
    main()
