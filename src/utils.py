import os

def check_token(token):
    return token.startswith("hf_") and len(token) > 10

def save_temp_file(uploaded_file):
    path = os.path.join(os.getcwd(), uploaded_file.name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path

def cleanup(path):
    if os.path.exists(path):
        os.remove(path)