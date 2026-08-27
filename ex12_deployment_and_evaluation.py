"""
Ex. No: 12
DEPLOYMENT AND EVALUATION OF A GENERATIVE AI APPLICATION USING CLOUD-BASED APIs AND AI FRAMEWORKS

Aim:
To deploy a Generative AI text-generation application as a web service using the Gradio
framework, and to evaluate its output quality using standard NLP evaluation metrics.
"""

import gradio as gr
from transformers import pipeline
import evaluate

# ---------- 1. Evaluate Generated Output ----------
print("=== Evaluating Model Output with ROUGE ===")
rouge = evaluate.load("rouge")

generated_summaries = [
    "AI models generate new content such as text and images.",
]

reference_summaries = [
    "Generative AI models are capable of producing new content including text and images.",
]

scores = rouge.compute(predictions=generated_summaries, references=reference_summaries)
print("ROUGE Evaluation Scores:", scores)
print()

# ---------- 2. Build and Deploy the App ----------
print("=== Building & Launching Gradio Web App ===")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_text(input_text):
    if not input_text or not input_text.strip():
        return ""
    result = summarizer(input_text, max_length=45, min_length=15, do_sample=False)
    return result[0]["summary_text"]

demo = gr.Interface(
    fn=summarize_text,
    inputs=gr.Textbox(lines=8, label="Enter text to summarize"),
    outputs=gr.Textbox(label="Generated Summary"),
    title="GenAI Text Summarizer",
    description="A cloud-deployable Generative AI summarization app built with Gradio."
)

if __name__ == "__main__":
    # Set share=True if you want a public temporary link
    demo.launch(share=False)
