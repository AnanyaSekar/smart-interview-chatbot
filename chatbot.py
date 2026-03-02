from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load knowledge from file
questions = []
answers = []

with open("knowledge.txt", "r", encoding="utf-8") as file:
    for line in file:
        if "|" in line:
            q, a = line.strip().split("|")
            questions.append(q.lower())
            answers.append(a)

vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words='english')
X = vectorizer.fit_transform(questions)

def chatbot_response(user_input):
    user_input = user_input.lower()
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()

    if similarity[0][index] < 0.15:
        return "Sorry, I don't understand that."
    else:
        return answers[index]

print("AI Interview Chatbot (type 'exit' to quit)")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    response = chatbot_response(user_input)
    print("Bot:", response)