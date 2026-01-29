import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from src.engine import PDFEngine

load_dotenv()
st.set_page_config(page_title="PDF Chat", layout="centered")

def main():
    st.header("PDF Chatbot")
    
    with st.sidebar:
        key = st.text_input("Hugging Face Token", type="password", value=os.getenv("HUGGINGFACEHUB_API_TOKEN"))
        file = st.file_uploader("Upload PDF", type="pdf")

    if not key or not key.startswith("hf_"):
        st.warning("Please enter a valid Hugging Face API Token.")
        return

    if file:
        if "chain" not in st.session_state or st.session_state.get("file_name") != file.name:
            with st.spinner("Indexing..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(file.getvalue())
                    tmp_path = tmp.name
                
                try:
                    engine = PDFEngine(key)
                    st.session_state.chain = engine.build_chain(tmp_path)
                    st.session_state.file_name = file.name
                finally:
                    os.remove(tmp_path)
                st.success("Ready!")

        if prompt := st.chat_input("Ask a question"):
            with st.chat_message("user"):
                st.write(prompt)
            
            with st.chat_message("assistant"):
                response = st.session_state.chain.invoke({"query": prompt})
                st.write(response["result"])

if __name__ == "__main__":
    main()