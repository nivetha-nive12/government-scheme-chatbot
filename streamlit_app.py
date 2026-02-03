import streamlit as st
from app import ask

st.title("Gov Scheme Chatbot")

st.write("Ask questions about Indian government schemes!")

question = st.text_input("Enter your question:")

if question:
    with st.spinner("Generating answer..."):
        answer = ask(question)
    st.write("**Answer:**")
    st.write(answer)
