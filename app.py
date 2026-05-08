import gradio as gr
from huggingface_hub import InferenceClient
import os

HF_TOKEN = os.environ["HF_TOKEN"]
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"


client = InferenceClient(
    api_key=HF_TOKEN,
    model=MODEL_NAME
)

def chat(message, history):
    completion = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "user",
            "content": message
        }
    ]
    )

    return completion.choices[0].message.content

gr.ChatInterface(
    fn=chat, 
).launch()