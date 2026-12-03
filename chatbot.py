import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data on first run
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(resource, quiet=True)

FAQS = [
    {
        "question": "How do I reset my password?",
        "answer": "Click 'Forgot Password' on the login screen, enter your email address, and follow the reset link sent to your inbox."
    },
    {
        "question": "What are your customer support hours?",
        "answer": "Our support team is available Sunday through Thursday from 9:00 AM to 6:00 PM."
    },
    {
        "question": "Can I cancel or reschedule my appointment?",
        "answer": "Yes, you can cancel or reschedule up to 24 hours in advance through your account dashboard or by contacting support."
    },
    {
        "question": "Do you offer a free trial or refund?",
        "answer": "We offer a 7-day free trial on new plans and full refunds within 14 days of purchase if you're not satisfied."
    },
    {
        "question": "How can I contact a human agent?",
        "answer": "Type 'agent' or email support@example.com and a team member will follow up with you."
    }
]

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def preprocess(text: str) -> str:
    text = text.lower()
    tokens = word_tokenize(text)
    cleaned = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in string.punctuation and token not in stop_words
    ]
    return " ".join(cleaned)


class FAQChatbot:
    def __init__(self, faqs: list[dict], threshold: float = 0.2):
        self.faqs = faqs
        self.threshold = threshold
        self.vectorizer = TfidfVectorizer()
        processed_questions = [preprocess(item["question"]) for item in self.faqs]
        self.faq_vectors = self.vectorizer.fit_transform(processed_questions)

    def get_response(self, user_query: str) -> tuple[str, float]:
        processed_query = preprocess(user_query)
        if not processed_query.strip():
            return "Could you please type a question so I can help?", 0.0

        query_vec = self.vectorizer.transform([processed_query])
        similarities = cosine_similarity(query_vec, self.faq_vectors).flatten()
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])

        if best_score < self.threshold:
            return (
                "I'm not sure I found an exact match for that. Try asking about passwords, support hours, appointments, refunds, or reaching a human agent.",
                best_score,
            )

        return self.faqs[best_idx]["answer"], best_score


def main():
    bot = FAQChatbot(FAQS, threshold=0.2)
    print("FAQ Chatbot ready! Type 'quit' or 'exit' to stop.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Goodbye!")
            break

        reply, score = bot.get_response(user_input)
        print(f"Bot ({score:.2f}): {reply}\n")


if __name__ == "__main__":
    main()