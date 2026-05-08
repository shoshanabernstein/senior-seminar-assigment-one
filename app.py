from huggingface_hub import InferenceClient
import gradio as gr
import os

HF_TOKEN = os.environ["HF_TOKEN"]

client = InferenceClient(
    api_key=HF_TOKEN
)

# 👇 This is the function Gradio will call
def chat(user_message, history):
    completion = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V4-Pro:featherless-ai",
        messages=[
            {"role": "user", "content": user_message}
        ],
    )

    return completion.choices[0].message["content"]


# 👇 Gradio UI
demo = gr.ChatInterface(
    fn=chat,
    title="Chatbot"
)

demo.launch()