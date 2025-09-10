import csv
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load CSV
questions = []
answers = []

with open('faq.csv', newline='', encoding='utf-8') as csvfile:
    reader = csv.DictReader(csvfile)
    for row in reader:
        questions.append(row['question'])
        answers.append(row['answer'])

# Vectorize questions
vectorizer = CountVectorizer().fit(questions)
question_vectors = vectorizer.transform(questions)

def get_response(user_input):
    user_vector = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vector, question_vectors).flatten()
    best_match_index = similarity.argmax()
    best_score = similarity[best_match_index]

    if best_score < 0.2:
        return "Sorry, I don't understand that. Can you try rephrasing?"

    return answers[best_match_index]




