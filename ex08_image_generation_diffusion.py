"""
Ex. No: 8
IMAGE GENERATION APPLICATION USING DIFFUSION MODELS

Aim:
To implement an image generation application using a pre-trained Diffusion Model
(Stable Diffusion) that synthesises images from text prompts.
"""

from diffusers import StableDiffusionPipeline
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

print(f"Loading Stable Diffusion pipeline on {device} ({dtype})...")
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=dtype
)
pipe = pipe.to(device)

prompt = "A futuristic city skyline at sunset, digital art, highly detailed"
print(f"Generating image for prompt: '{prompt}'...")

image = pipe(
    prompt,
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

image.save("generated_city.png")
print("Image generated and saved as generated_city.png")
