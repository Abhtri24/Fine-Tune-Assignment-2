import gradio as gr
from src.inference import answer

def respond(q):
    if not q.strip():
        return "Please ask something!"
    return answer(q)

demo = gr.Interface(
    fn=respond,
    inputs=gr.Textbox(label="Ask about candidates"),
    outputs=gr.Textbox(label="Answer"),
    title="Resume Q&A Assistant",
    description="Fine-tuned Flan-T5 using LoRA",
    examples=[
        ["Who is Abhinav Tripathi?"],
        ["What is OrangeGPT?"],
        ["Who has higher CGPA?"],
    ]
)

if __name__ == "__main__":
    demo.launch()