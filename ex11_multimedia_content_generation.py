"""
Ex. No: 11
AI-BASED CONTENT GENERATION SYSTEM FOR TEXT, IMAGE AND MULTIMEDIA APPLICATIONS

Aim:
To develop an integrated AI-based content generation system that produces text,
image and audio content from a single high-level user input.
"""

from transformers import pipeline
from diffusers import StableDiffusionPipeline
from gtts import gTTS
import torch

topic = "The benefits of renewable energy"
print(f"Topic: '{topic}'\n")

# 1. Text generation
print("=== 1. Generating Text (Flan-T5) ===")
text_generator = pipeline("text2text-generation", model="google/flan-t5-base")
text_prompt = f"Write a short, engaging paragraph about: {topic}"
generated_text = text_generator(text_prompt, max_length=80)[0]["generated_text"]
print("Generated Text:\n", generated_text)

# 2. Image generation (derived prompt)
print("\n=== 2. Generating Image (Stable Diffusion) ===")
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

image_prompt = f"An illustration representing {topic}, digital art"
sd_pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=dtype
).to(device)

image = sd_pipe(image_prompt, num_inference_steps=25).images[0]
image.save("content_image.png")
print("Image saved as content_image.png")

# 3. Audio generation (text-to-speech)
print("\n=== 3. Generating Audio (gTTS) ===")
tts = gTTS(text=generated_text, lang="en")
tts.save("content_audio.mp3")
print("Audio saved as content_audio.mp3")
print("\nAll multimedia content generated successfully!")
