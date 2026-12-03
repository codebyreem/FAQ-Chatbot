const FAQS = [
  {
    question: "How do I reset my password or recover my account?",
    answer: "Click 'Forgot Password' on the login screen, enter your email address, and follow the reset link sent to your inbox."
  },
  {
    question: "What are your customer support hours and opening times?",
    answer: "Our support team is available Sunday through Thursday from 9:00 AM to 6:00 PM."
  },
  {
    question: "Can I cancel or reschedule my appointment or booking?",
    answer: "Yes, you can cancel or reschedule up to 24 hours in advance through your account dashboard or by contacting support."
  },
  {
    question: "Do you offer a free trial or refund policy?",
    answer: "We offer a 7-day free trial on new plans and full refunds within 14 days of purchase if you're not satisfied."
  },
  {
    question: "How can I contact a human agent or talk to support?",
    answer: "Email support@example.com or call +1 (555) 234-5678 and a team member will assist you directly."
  },
  {
    question: "What payment methods do you accept?",
    answer: "We accept Visa, Mastercard, Apple Pay, Google Pay, and bank transfers."
  }
];

const STOP_WORDS = new Set([
  "i", "me", "my", "we", "our", "you", "your", "it", "its", "is", "are", "was",
  "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
  "a", "an", "the", "and", "but", "if", "or", "as", "of", "at", "by", "for",
  "with", "about", "to", "from", "in", "out", "on", "off", "can", "could",
  "should", "would", "what", "when", "where", "who", "how", "why"
]);

// Basic NLP preprocessing: lowercase, remove punctuation, tokenize, stop-words, light stemming
function preprocess(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((word) => word && !STOP_WORDS.has(word))
    .map((word) => word.replace(/(ing|ed|es|s)$/, ""));
}

// Build TF-IDF vectors across all FAQ questions
const tokenizedDocs = FAQS.map((item) => preprocess(item.question));
const vocabulary = Array.from(new Set(tokenizedDocs.flat()));

const idf = {};
vocabulary.forEach((term) => {
  const docsWithTerm = tokenizedDocs.filter((doc) => doc.includes(term)).length;
  idf[term] = Math.log((FAQS.length + 1) / (docsWithTerm + 1)) + 1;
});

function toTfIdfVector(tokens) {
  if (tokens.length === 0) return vocabulary.map(() => 0);
  return vocabulary.map((term) => {
    const tf = tokens.filter((t) => t === term).length / tokens.length;
    return tf * (idf[term] || 0);
  });
}

function cosineSimilarity(vecA, vecB) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dot += vecA[i] * vecB[i];
    normA += vecA[i] * vecA[i];
    normB += vecB[i] * vecB[i];
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

const faqVectors = tokenizedDocs.map(toTfIdfVector);

function getBotReply(userText) {
  const tokens = preprocess(userText);
  if (tokens.length === 0) {
    return {
      text: "Could you type a bit more detail so I can match your question?",
      score: 0
    };
  }

  const queryVec = toTfIdfVector(tokens);
  let bestIndex = 0;
  let bestScore = -1;

  faqVectors.forEach((vec, idx) => {
    const score = cosineSimilarity(queryVec, vec);
    if (score > bestScore) {
      bestScore = score;
      bestIndex = idx;
    }
  });

  if (bestScore < 0.2) {
    return {
      text: "I couldn't find an exact FAQ for that. Try asking about passwords, support hours, appointments, refunds, payments, or contacting an agent.",
      score: bestScore
    };
  }

  return {
    text: FAQS[bestIndex].answer,
    score: bestScore
  };
}

// UI wiring
const chatWindow = document.getElementById("chat-window");
const chatForm = document.getElementById("chat-form");
const userInput = document.getElementById("user-input");
const suggestions = document.getElementById("suggestions");

function appendMessage(text, sender, score = null) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${sender}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  wrapper.appendChild(bubble);

  if (sender === "bot" && score !== null) {
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = `Match confidence: ${Math.round(score * 100)}%`;
    wrapper.appendChild(meta);
  }

  chatWindow.appendChild(wrapper);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function handleSend(text) {
  const trimmed = text.trim();
  if (!trimmed) return;

  appendMessage(trimmed, "user");
  userInput.value = "";

  const reply = getBotReply(trimmed);
  setTimeout(() => {
    appendMessage(reply.text, "bot", reply.score);
  }, 220);
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  handleSend(userInput.value);
});

suggestions.addEventListener("click", (e) => {
  if (e.target.tagName === "BUTTON") {
    handleSend(e.target.dataset.q);
  }
});