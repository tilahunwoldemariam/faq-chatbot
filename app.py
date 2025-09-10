from flask import Flask, render_template, request, jsonify
import csv
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load FAQ data
questions = []
answers = []
with open('faq.csv', newline='', encoding='utf-8') as csvfile:
    reader = csv.DictReader(csvfile)
    for row in reader:
        questions.append(row['question'])
        answers.append(row['answer'])

vectorizer = CountVectorizer().fit(questions)
question_vectors = vectorizer.transform(questions)

def get_response(user_input):
    input_vector = vectorizer.transform([user_input])
    similarity = cosine_similarity(input_vector, question_vectors)
    index = similarity.argmax()
    return answers[index]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    user_input = request.json.get("question")
    response = get_response(user_input)
    return jsonify({"answer": response})

if __name__ == "__main__":
    app.run(debug=True)
