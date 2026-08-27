"""
Ex. No: 3
CONVERSATIONAL AI CHATBOT USING TRANSFORMER-BASED LANGUAGE MODELS

Aim:
To build a conversational AI chatbot capable of holding a multi-turn dialogue using
a transformer-based language model (DialoGPT).
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

print("Loading DialoGPT model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")

chat_history_ids = None

print("\nChatbot ready! Type 'quit' to exit.")
for step in range(5):
    user_input = input(">> User: ")
    if user_input.lower().strip() == "quit":
        break

    # Encode the new user input, add the eos_token and return a tensor in Pytorch
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt")

    # Append the new user input tokens to the chat history
    bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1) if chat_history_ids is not None else new_input_ids

    # Generate a response while limiting the total chat history to 1000 tokens
    chat_history_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_k=50,
        top_p=0.9
    )

    # Decode and print response
    response = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    print(f"Bot: {response}")
