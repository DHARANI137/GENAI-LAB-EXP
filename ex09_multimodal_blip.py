"""
Ex. No: 9
MULTIMODAL AI APPLICATION INTEGRATING TEXT AND IMAGE INPUTS

Aim:
To develop a multimodal AI application that processes both text and image inputs
using a pre-trained vision-language model (BLIP) to perform image captioning
and visual question answering.
"""

from transformers import BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering
from PIL import Image
import requests
import io

image_url = "https://images.unsplash.com/photo-1519125323398-675f0ddb6308"
print(f"Fetching image from: {image_url}")
headers = {"User-Agent": "Mozilla/5.0"}
response = requests.get(image_url, headers=headers, stream=True)
raw_image = Image.open(io.BytesIO(response.content)).convert("RGB")

# ---------- Image Captioning ----------
print("\n=== 1. Image Captioning ===")
cap_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
cap_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

inputs = cap_processor(raw_image, return_tensors="pt")
caption_ids = cap_model.generate(**inputs, max_new_tokens=30)
caption = cap_processor.decode(caption_ids[0], skip_special_tokens=True)
print("Generated Caption:", caption)

# ---------- Visual Question Answering ----------
print("\n=== 2. Visual Question Answering (VQA) ===")
vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

question = "What animal is in the picture?"
vqa_inputs = vqa_processor(raw_image, question, return_tensors="pt")
answer_ids = vqa_model.generate(**vqa_inputs)
answer = vqa_processor.decode(answer_ids[0], skip_special_tokens=True)
print("Question:", question)
print("Answer:", answer)
