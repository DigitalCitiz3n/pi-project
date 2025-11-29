"""
camera_quiz_keyboard.py

Runs continuously and waits for keyboard trigger (press Enter) to capture an image.
When triggered:
 - captures a single frame from the default camera using OpenCV
 - encodes it as a base64 data URI
 - sends it to an LLM (vision-capable) to extract text (no OCR libs)
 - asks the user: "Processing done, what would you like me to do next?"
 - if user types "quiz me", requests 5 MCQs (A-D) from the LLM, runs interactive quiz, scores.

Usage:
  python camera_quiz_keyboard.py
Requirements:
  pip install openai opencv-python numpy
Environment:
  set OPENAI_API_KEY to your OpenAI/compatible provider API key
Notes:
  - Adjust MODEL_NAME to a vision-capable model available to you.
"""

import os
import sys
import time
import base64
import json

import cv2
import openai
from openai import OpenAI
# ---------------- Configuration ----------------
MODEL_NAME = "gpt-4o-mini"   # Replace with your vision-capable model
CAPTURE_DELAY = 0.5
CAMERA_INDEX = 0

API_KEY_ENVVAR = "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"
# ---------------- OpenAI client setup ----------------
openai_api_key = API_KEY_ENVVAR
client = OpenAI(api_key=API_KEY_ENVVAR)
if not client:
    print("ERROR: OPENAI_API_KEY environment variable not set.")
    sys.exit(1)
openai.api_key = openai_api_key

# ---------------- Camera capture ----------------
def capture_image_from_camera(save_path: str = None):
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}.")
    time.sleep(0.2)  # Warm up camera
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError("Failed to capture image from camera.")
    ret, buf = cv2.imencode(".jpg", frame)
    if not ret:
        raise RuntimeError("Failed to encode image to JPEG.")
    img_bytes = buf.tobytes()
    if save_path:
        with open(save_path, "wb") as f:
            f.write(img_bytes)
    return img_bytes

def image_bytes_to_data_uri(img_bytes: bytes, ext="jpeg"):
    b64 = base64.b64encode(img_bytes).decode("ascii")
    return f"data:image/{ext};base64,{b64}"

# ---------------- LLM helpers ----------------
def extract_text_from_image_with_llm(data_uri: str) -> str:
    system_prompt = (
        "You are a document text-extraction assistant. When given an image (as a data URI) "
        "that contains a scan/photo of a paper, extract and return ONLY the text content in "
        "plain text format. Do not add commentary, summaries, or extra markup."
    )
    user_prompt = "Here is the document image. Please extract the textual content:\n\n" + data_uri
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,
        max_tokens=3000,
    )
    # Corrected access using dot notation
    return resp.choices[0].message.content.strip()

def request_quiz_json_from_llm(document_text: str) -> dict:
    system_prompt = (
        "You are a skilled educational assistant. Your task is to read the document provided by the user, "
        "analyze its content thoroughly, and generate FIVE multiple-choice questions that accurately reflect "
        "the key information, concepts, and facts in the document. Each question must have exactly four answer "
        "choices labeled A, B, C, D, with exactly one correct answer. "
        "Return ONLY a valid JSON object with the following structure:\n"
        "{\n"
        "  \"title\": \"Optional quiz title based on document\",\n"
        "  \"questions\": [\n"
        "    {\n"
        "      \"q\": \"Question text\",\n"
        "      \"choices\": {\"A\": \"Option A text\", \"B\": \"Option B text\", \"C\": \"Option C text\", \"D\": \"Option D text\"},\n"
        "      \"answer\": \"A/B/C/D\"\n"
        "    },\n"
        "    ... 4 more questions ...\n"
        "  ]\n"
        "}\n"
        "Ensure the questions are directly based on the document, and do not invent unrelated information. "
        "Do not include explanations, notes, or text outside the JSON object."
    )
    user_prompt = "Document text:\n\n" + document_text + "\n\nNow create the quiz JSON."
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":user_prompt}
        ],
        temperature=0.25,
        max_tokens=1000,
    )
    raw = resp.choices[0].message.content.strip()
    # remove code fences if present
    if raw.startswith("```"):
        parts = raw.split("```")
        for part in parts:
            if part.strip().startswith("{"):
                raw = part.strip()
                break
    try:
        quiz = json.loads(raw)
        return quiz
    except json.JSONDecodeError:
        # try finding JSON substring
        s = raw.find("{")
        e = raw.rfind("}")
        if s != -1 and e != -1:
            candidate = raw[s:e+1]
            try:
                quiz = json.loads(candidate)
                return quiz
            except Exception:
                pass
        raise RuntimeError("Failed to parse JSON from LLM response. Raw:\n" + raw)

def run_quiz_interactive(quiz_json: dict):
    questions = quiz_json.get("questions", [])
    if not questions:
        print("No questions found in the quiz JSON.")
        return
    correct = 0
    total = len(questions)
    print("\nStarting quiz. Type A/B/C/D (case-insensitive) and press Enter.\n")
    for i, q in enumerate(questions, start=1):
        print(f"Q{i}: {q.get('q')}")
        choices = q.get("choices", {})
        for L in ["A","B","C","D"]:
            if L in choices:
                print(f"  {L}. {choices[L]}")
        ans = ""
        while True:
            ans = input("Your answer: ").strip().upper()
            if ans in ["A","B","C","D"]:
                break
            print("Please answer with A, B, C, or D.")
        if ans == q.get("answer","").upper():
            print("Correct!\n")
            correct += 1
        else:
            print(f"Incorrect. Correct answer: {q.get('answer','?')}\n")
    print(f"Quiz finished. Score: {correct}/{total}")

# ---------------- Main loop ----------------
def main_loop():
    print("=== Camera Quiz Service ===")
    print("Press Enter to trigger capture, or type 'quit' to stop.\n")
    try:
        while True:
            cmd = input("Press Enter to capture, or 'quit' to stop: ").strip().lower()
            if cmd == "quit":
                print("Stopping.")
                break

            print("Capturing image...")
            try:
                img_bytes = capture_image_from_camera(save_path="captured.jpg")
            except Exception as e:
                print("Error capturing image:", e)
                continue
            print("Image saved as captured.jpg")
            data_uri = image_bytes_to_data_uri(img_bytes, ext="jpeg")

            print("Sending image to LLM for text extraction...")
            try:
                extracted_text = extract_text_from_image_with_llm(data_uri)
            except Exception as e:
                print("Error extracting text from image via LLM:", e)
                continue

            with open("extracted_text.txt", "w", encoding="utf-8") as f:
                f.write(extracted_text)

            print("\nProcessing done, what would you like me to do next? (type 'quiz me' to start a quiz, 'show' to display text, anything else to continue listening)")
            choice = input("> ").strip().lower()
            if choice in ("show","print","display"):
                print("\n--- Extracted Text ---\n")
                print(extracted_text)
                print("\n--- End ---\n")
                choice = input("Now type 'quiz me' to generate a quiz, or anything else to continue: ").strip().lower()

            if choice == "quiz me":
                print("Requesting quiz from LLM...")
                try:
                    quiz_json = request_quiz_json_from_llm(extracted_text)
                except Exception as e:
                    print("Failed to obtain quiz from LLM:", e)
                    continue
                run_quiz_interactive(quiz_json)
            else:
                print("Continuing...\n")

    except KeyboardInterrupt:
        print("Interrupted by user. Exiting.")

if __name__ == "__main__":
    main_loop()
