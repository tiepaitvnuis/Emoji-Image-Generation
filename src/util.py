import torch
import os
import gdown
import zipfile

def rescale(value, in_range, out_range, clamp=False):
    in_min, in_max = in_range
    out_min, out_max = out_range

    in_span = in_max - in_min
    out_span = out_max - out_min

    scaled_value = (value - in_min) / (in_span + 1e-8)
    rescaled_value = out_min + (scaled_value * out_span)

    if clamp:
        rescaled_value = torch.clamp(rescaled_value, out_min, out_max)

    return rescaled_value

def download_model_weights():
    url = "https://drive.google.com/uc?id=154xvdW1b73gbQQu15oL-Gx1jPtnGc7Vh"
    zip_name = "sd_blobs_emoji_weight.zip"
    weights_dir = "weights"
    
    if os.path.exists(weights_dir) and os.listdir(weights_dir):
        print("Weights already exist, skipping download.")
        return

    try:
        print("Downloading model weights...")
        gdown.download(url, zip_name, quiet=False)
        
        print("Extracting weights to current directory...")
        with zipfile.ZipFile(zip_name, "r") as zip_ref:
            zip_ref.extractall()  
            
        print(f"Weights extracted to: {os.path.abspath(weights_dir)}")
        
    except Exception as e:
        print(f"Error downloading weights: {str(e)}")
        raise
    finally:
        if os.path.exists(zip_name):
            os.remove(zip_name)
            print("Cleaned up zip file")