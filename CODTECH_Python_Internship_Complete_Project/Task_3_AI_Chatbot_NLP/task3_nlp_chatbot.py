"""
Task 3: AI Chatbot with NLP

This script builds a simple NLP chatbot using:
- NLTK
- TF-IDF vectorization
- Cosine similarity

Deliverable:
- Python script
- Working chatbot
"""

import string
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("wordnet", quiet=True)

from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

knowledge_base = {
    "greeting": {
        "patterns": ["hello", "hi", "hey", "good morning", "good evening", "how are you"],
        "response": "Hello! I am your CODTECH internship chatbot. Ask me about Python, APIs, reports, or machine learning."
    },
    "python": {
        "patterns": ["what is python", "explain python", "python programming", "use of python"],
        "response": "Python is a high-level programming language used for web development, data analysis, automation, AI, and machine learning."
    },
    "api": {
        "patterns": ["what is api", "explain api", "api integration", "public api"],
        "response": "An API allows two software systems to communicate. In Task 1, Python fetches data from a public weather API."
    },
    "visualization": {
        "patterns": ["what is data visualization", "explain visualization", "matplotlib dashboard", "graphs in python"],
        "response": "Data visualization means showing data using charts and graphs. Matplotlib is used to create dashboards in Python."
    },
    "report": {
        "patterns": ["what is automated report generation", "pdf report", "reportlab", "generate report"],
        "response": "Automated report generation uses code to read data, analyze it, and create formatted reports like PDFs."
    },
    "machine_learning": {
        "patterns": ["what is machine learning", "explain ml", "classification model", "spam detection"],
        "response": "Machine learning allows computers to learn patterns from data. In Task 4, a spam detection model is built using scikit-learn."
    },
    "internship": {
        "patterns": ["tell me about internship", "codtech internship", "internship tasks", "what are the tasks"],
        "response": "The four internship tasks are API visualization, automated report generation, NLP chatbot, and ML model implementation."
    },
    "goodbye": {
        "patterns": ["bye", "goodbye", "see you", "exit", "quit"],
        "response": "Goodbye! Best of luck with your CODTECH internship submission."
    }
}

training_sentences = []
intent_names = []

for intent, content in knowledge_base.items():
    for pattern in content["patterns"]:
        training_sentences.append(pattern)
        intent_names.append(intent)

def preprocess_text(text):
    """
    Converts text to lowercase, removes punctuation, tokenizes, and lemmatizes.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

processed_training_sentences = [preprocess_text(sentence) for sentence in training_sentences]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_training_sentences)

def chatbot_response(user_input):
    """
    Finds the closest matching intent and returns a chatbot response.
    """
    processed_input = preprocess_text(user_input)
    input_vector = vectorizer.transform([processed_input])
    similarities = cosine_similarity(input_vector, tfidf_matrix)

    best_match_index = similarities.argmax()
    best_score = similarities[0, best_match_index]

    if best_score < 0.20:
        return "Sorry, I did not understand that. Please ask about Python, API, reports, NLP, or machine learning."

    matched_intent = intent_names[best_match_index]
    return knowledge_base[matched_intent]["response"]

def start_chatbot():
    """
    Starts an interactive chatbot.
    """
    print("CODTECH NLP Chatbot is running.")
    print("Type 'exit' to stop.")
    while True:
        user_text = input("You: ")
        if user_text.lower().strip() in ["exit", "quit", "bye"]:
            print("Bot:", chatbot_response(user_text))
            break
        print("Bot:", chatbot_response(user_text))

if __name__ == "__main__":
    print("Sample chatbot demo:")
    sample_questions = [
        "hello",
        "what is python",
        "what is api",
        "what is automated report generation",
        "what is machine learning",
        "bye"
    ]

    for question in sample_questions:
        print("User:", question)
        print("Bot :", chatbot_response(question))
        print("-" * 50)

    # Uncomment below to chat manually:
    # start_chatbot()
