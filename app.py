import os
import base64
import torch
import streamlit as st
from src.load_model import load_model
from src.generate import generate_image
from src.util import download_model_weights


def image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


if not os.path.exists("weights"):
    download_model_weights()


def inference(prompt):
    image = generate_image(
        prompt,
        diffusion=diffusion,
        vae=vae,
        text_encoder=clip,
        scheduler=noise_scheduler,
        num_inference_steps=100,
        seed=None,
        device='cuda' if torch.cuda.is_available() else 'cpu',
    )
    return image


def create_header():
    with st.Row():
        with st.Column(scale=1):
            logo_base64 = image_to_base64("static/aivn_logo.png")
            st.HTML(f"""
            <img src="data:image/png;base64,{logo_base64}" 
                alt="Logo" 
                style="height: 120px; width: auto; margin-right: 20px; margin-bottom: 20px;">
            """)

        with st.Column(scale=4):
            st.Markdown(
                """
                <div style="display: flex; justify-content: space-between; align-items: center; padding: 0 15px;">
                    <div>
                        <h1 style="margin-bottom: 0;">🎨 Stable Diffusion Demo</h1>
                        <p style="margin-top: 0.5em; color: #666;">🖼️ Text-to-Image Generation Application 🌈</p>
                    </div>
                    <div style="text-align: right; border-left: 2px solid #ddd; padding-left: 20px;">
                        <h3 style="margin: 0; color: #2c3e50;">🚀 AIO2024 Module 09 Project 🤗</h3>
                        <p style="margin: 0; color: #7f8c8d;">🎉 Emoji Image Generation using Stable Diffusion ✨</p>
                    </div>
                </div>
                """)


def create_footer():
    footer_html = """
    <style>
        .sticky-footer {
            position: fixed;
            bottom: 0;
            left: 0;
            width: 100%;
            background: white;
            padding: 10px;
            box-shadow: 0 -2px 10px rgba(0,0,0,0.1);
            z-index: 1000;
        }
        .content-wrap {
            padding-bottom: 60px; /* Footer height + extra spacing */
        }
    </style>
    
    <div class="sticky-footer">
        <div style="text-align: center; font-size: 14px;">
            Created by <a href="https://vlai.work" target="_blank" style="color: #007BFF; text-decoration: none;">VLAI</a>
            • AI VIETNAM
        </div>
    </div>
    """
    return st.HTML(footer_html)


custom_css = """
.gradio-container {min-height: 100vh;} 
.content-wrap {padding-bottom: 60px;}
.full-width-btn {
    width: 100% !important;
    height: 50px !important;
    font-size: 18px !important;
    margin-top: 20px !important;
    background: linear-gradient(45deg, #FF6B6B, #4ECDC4) !important;
    color: white !important;
    border: none !important;
}
.full-width-btn:hover {
    background: linear-gradient(45deg, #FF5252, #3CB4AC) !important;
}
"""

with st.Blocks(css=custom_css) as demo:
    create_header()

    # Main content
    with st.Row(equal_height=True, variant="panel"):
        vae, clip, diffusion, noise_scheduler = load_model()

        with st.Column():
            # Input and Output in a single row
            with st.Row():
                prompt_input = st.Textbox(
                    label="Enter a text prompt:", scale=2)
                output_image = st.Image(label="Generated Image", scale=1)

            # Generate button in its own row with full width
            with st.Row():
                submit_button = st.Button(
                    "Generate 🎨",
                    scale=1,
                    elem_classes="full-width-btn"
                )

        submit_button.click(inference, inputs=prompt_input,
                            outputs=output_image)

    create_footer()

if __name__ == "__main__":
    demo.launch(allowed_paths=["static/aivn_logo.png"])
