from transformers import pipeline

classification = pipeline("Sentiment-analysis", model="microsoft/DialoGPT-small")
result = classification("How was the movie")
print(result)