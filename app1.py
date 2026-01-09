import os
import base64
import torch
import streamlit as st
from src.load_model import load_model
from src.generate import generate_image
from src.util import download_model_weights

# Page config
st.set_page_config(
    page_title="🎨 Stable Diffusion Demo",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

def image_to_base64(image_path):
    """Convert image to base64 string"""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except FileNotFoundError:
        return None

@st.cache_resource
def load_models():
    """Load models with caching to avoid reloading on every run"""
    if not os.path.exists("weights"):
        with st.spinner("Downloading model weights..."):
            download_model_weights()
    
    with st.spinner("Loading models..."):
        return load_model()

def inference(prompt):
    """Generate image from prompt"""
    try:
        image = generate_image(
            prompt,
            diffusion=st.session_state.diffusion,
            vae=st.session_state.vae,
            text_encoder=st.session_state.clip,
            scheduler=st.session_state.noise_scheduler,
            num_inference_steps=100,
            seed=None,
            device='cuda' if torch.cuda.is_available() else 'cpu',
        )
        return image
    except Exception as e:
        st.error(f"Error generating image: {str(e)}")
        return None

def create_header():
    """Create the header section"""
    # Custom CSS for styling
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .header-content {
        display: flex;
        align-items: center;
        justify-content: space-between;
        color: white;
    }
    .logo-section {
        display: flex;
        align-items: center;
    }
    .title-section h1 {
        color: white !important;
        margin-bottom: 0.5rem;
        font-size: 2.5rem;
    }
    .title-section p {
        color: #f0f0f0 !important;
        margin: 0;
        font-size: 1.2rem;
    }
    .project-info {
        text-align: right;
        border-left: 2px solid rgba(255,255,255,0.3);
        padding-left: 1.5rem;
    }
    .project-info h3 {
        color: #FFD700 !important;
        margin: 0;
        font-size: 1.5rem;
    }
    .project-info p {
        color: #f0f0f0 !important;
        margin: 0;
        font-size: 1rem;
    }
    .generate-btn {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4) !important;
        color: white !important;
        border: none !important;
        padding: 0.75rem 2rem !important;
        font-size: 1.2rem !important;
        border-radius: 10px !important;
        font-weight: bold !important;
    }
    .stButton > button {
        width: 100%;
        height: 60px;
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white;
        border: none;
        font-size: 18px;
        font-weight: bold;
        border-radius: 10px;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(45deg, #FF5252, #3CB4AC);
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    .footer {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        background: white;
        padding: 10px;
        text-align: center;
        box-shadow: 0 -2px 10px rgba(0,0,0,0.1);
        z-index: 1000;
    }
    .main > div {
        padding-bottom: 60px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header HTML
    logo_base64 = image_to_base64("static/aivn_logo.png")
    logo_img = f'<img src="data:image/png;base64,{logo_base64}" style="height: 80px; width: auto; margin-right: 20px;">' if logo_base64 else "🎨"
    
    st.markdown(f"""
    <div class="main-header">
        <div class="header-content">
            <div class="logo-section">
                {logo_img}
                <div class="title-section">
                    <h1>🎨 Stable Diffusion Demo</h1>
                    <p>🖼️ Text-to-Image Generation Application 🌈</p>
                </div>
            </div>
            <div class="project-info">
                <h3>🚀 AIO2024 Module 09 Project 🤗</h3>
                <p>🎉 Emoji Image Generation using Stable Diffusion ✨</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def create_footer():
    """Create the footer section"""
    st.markdown("""
    <div class="footer">
        <div style="font-size: 14px;">
            Created by <a href="https://vlai.work" target="_blank" style="color: #007BFF; text-decoration: none;">VLAI</a>
            • AI VIETNAM
        </div>
    </div>
    """, unsafe_allow_html=True)

def main():
    # Create header
    create_header()
    
    # Initialize models in session state
    if 'models_loaded' not in st.session_state:
        try:
            vae, clip, diffusion, noise_scheduler = load_models()
            st.session_state.vae = vae
            st.session_state.clip = clip
            st.session_state.diffusion = diffusion
            st.session_state.noise_scheduler = noise_scheduler
            st.session_state.models_loaded = True
            st.success("✅ Models loaded successfully!")
        except Exception as e:
            st.error(f"❌ Error loading models: {str(e)}")
            st.stop()
    
    # Main interface
    st.markdown("### 🎯 Generate Your Image")
    
    # Input section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        prompt_input = st.text_area(
            "Enter your text prompt:",
            placeholder="Describe the image you want to generate...",
            height=100,
            help="Be descriptive! The more detailed your prompt, the better the result."
        )
        
        # Generate button
        if st.button("🎨 Generate Image", key="generate_btn"):
            if prompt_input.strip():
                with st.spinner("🎨 Generating your image... This may take a moment..."):
                    generated_image = inference(prompt_input)
                    if generated_image is not None:
                        st.session_state.generated_image = generated_image
                        st.session_state.last_prompt = prompt_input
                        st.success("✨ Image generated successfully!")
                    else:
                        st.error("❌ Failed to generate image. Please try again.")
            else:
                st.warning("⚠️ Please enter a prompt first!")
    
    with col2:
        st.markdown("#### 💡 Tips for better results:")
        st.markdown("""
        - Be specific and descriptive
        - Include style keywords (e.g., "photorealistic", "oil painting")
        - Mention lighting and composition
        - Add emotion or mood descriptors
        """)
    
    # Display generated image
    if 'generated_image' in st.session_state:
        st.markdown("---")
        st.markdown("### 🖼️ Generated Image")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(
                st.session_state.generated_image, 
                caption=f"Generated from: '{st.session_state.last_prompt}'",
                use_column_width=True
            )
        
        # Download button
        if st.button("💾 Save Image"):
            st.success("Image saved! (Implementation depends on your save function)")
    
    # Add some spacing for footer
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Create footer
    create_footer()

if __name__ == "__main__":
    main()