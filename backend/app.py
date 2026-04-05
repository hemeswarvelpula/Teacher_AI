import os
import re
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from openai import OpenAI

# -----------------------------
# Flask + OpenAI setup
# -----------------------------
app = Flask(__name__)
CORS(app)  # Allow requests from React (localhost:3000 by default)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY environment variable is not set.\n"
        "On Windows PowerShell, run:\n"
        '  setx OPENAI_API_KEY "your_real_key_here"\n'
        "Then CLOSE and REOPEN the terminal and run python app.py again."
    )

client = OpenAI(api_key=OPENAI_API_KEY)


# -----------------------------
# Helper functions
# -----------------------------
def split_into_sentences(text: str):
    """
    Simple sentence splitter using punctuation.
    It won't be perfect, but good enough for study material.
    """
    text = text.strip()
    if not text:
        return []

    # Split on ., !, or ? followed by whitespace
    raw_sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    return sentences


def build_user_prompt(mode: str, sentence: str) -> str:
    """
    Build the prompt that tells the model:
    - what sentence to teach
    - what teaching style to use
    - that it must return ONLY JSON
    """
    return f"""
You are a professional teacher.

Teaching Style: {mode}

Sentence:
"{sentence}"

Return ONLY valid JSON in this format:

{{
  "simple_explanation": "...",
  "real_life_example": "...",
  "short_story": "..."
}}

Rules:
- No extra text outside JSON.
- Do not use markdown.
- Do not explain multiple sentences.
- Adapt tone to teaching style.
- Do not summarize.
- Focus only on the given sentence.
"""


def call_openai_for_sentence(mode: str, sentence: str) -> str:
    """
    Call OpenAI for ONE sentence and return a nicely formatted explanation string.
    """
    user_prompt = build_user_prompt(mode, sentence)

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.7,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a highly skilled human teacher. "
                    "Your job is to teach ONE sentence at a time. "
                    "Internally, think in three steps: "
                    "1) Simple Explanation, 2) Real-Life Example, 3) Short Story. "
                    "Then output ONLY the JSON requested by the user."
                ),
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    )

    content = completion.choices[0].message.content

    # Try to parse JSON from the model's response
    try:
        data = json.loads(content)
        simple = data.get("simple_explanation", "").strip()
        example = data.get("real_life_example", "").strip()
        story = data.get("short_story", "").strip()

        explanation_text = (
            "1. Simple Explanation:\n"
            f"{simple}\n\n"
            "2. Real-Life Example:\n"
            f"{example}\n\n"
            "3. Short Story:\n"
            f"{story}"
        )
        return explanation_text
    except Exception as e:
        # Fallback if parsing fails
        return (
            "Sorry, I could not fully understand the explanation for this sentence.\n\n"
            f"(Technical details: {e})"
        )


# -----------------------------
# Flask route
# -----------------------------
@app.route("/teach", methods=["POST"])
def teach():
    """
    POST /teach
    Body JSON: { "text": string, "mode": string }
    Returns: [ { "sentence": "...", "explanation": "..." }, ... ]
    """
    data = request.get_json(silent=True)

    if not data:
        return jsonify({"error": "Invalid JSON body."}), 400

    text = (data.get("text") or "").strip()
    mode = (data.get("mode") or "Adult Mode").strip()

    if not text:
        return jsonify({"error": "Field 'text' cannot be empty."}), 400

    sentences = split_into_sentences(text)
    if not sentences:
        return jsonify({"error": "No valid sentences found in the text."}), 400

    results = []
    for sentence in sentences:
        explanation = call_openai_for_sentence(mode, sentence)
        results.append(
            {
                "sentence": sentence,
                "explanation": explanation,
            }
        )

    return jsonify(results), 200


# -----------------------------
# Run server (development only)
# -----------------------------
if __name__ == "__main__":
    # On your machine you will open: http://localhost:5000
    app.run(host="0.0.0.0", port=5000, debug=True)  