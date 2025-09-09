from transformers import AutoModelForCausalLM, AutoTokenizer
import gradio as gr
import torch

tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")

input = "Hello, how are you?"
input_ids = tokenizer.encode(input + tokenizer.eos_token, return_tensors="pt")
output_ids = model.generate(input_ids, max_length=50, pad_token_id=tokenizer.eos_token_id)
response = tokenizer.decode(output_ids[:, input_ids.shape[-1]:], skip_special_tokens=True)
print(response)