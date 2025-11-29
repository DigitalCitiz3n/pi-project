"""
camera_quiz_keyboard.py

Runs continuously and waits for keyboard trigger (press Enter) to capture an image.
When triggered:
 - captures a single frame from the default camera using OpenCV
 - encodes it as a base64 data URI
 - sends it DIRECTLY to an LLM (vision-capable) to generate a quiz
 - runs interactive quiz and scores the user

Usage:
  python camera_quiz_keyboard.py
Requirements:
  pip install openai opencv-python
Environment:
  Set your OpenAI API key in the code (API_KEY_ENVVAR)
"""

import os
import sys
import time
import base64
import json

import cv2
from openai import OpenAI

# ---------------- Configuration ----------------
MODEL_NAME = "gpt-4o-mini"   # Vision-capable model
CAMERA_INDEX = 0

# Replace with your actual OpenAI API key
API_KEY_ENVVAR = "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"
# ---------------- OpenAI client setup ----------------
client = OpenAI(api_key=API_KEY_ENVVAR)

# ---------------- Camera capture ----------------
def capture_image_from_camera(save_path: str = None):
    """Capture image from camera and return as bytes"""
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

def image_bytes_to_base64(img_bytes: bytes) -> str:
    """Convert image bytes to base64 string"""
    return base64.b64encode(img_bytes).decode("ascii")

# ---------------- LLM helper ----------------
def request_quiz_from_image(img_base64: str) -> dict:
    """Send image directly to LLM and request quiz generation"""
    system_prompt = (
        "You are a skilled educational assistant. Your task is to analyze the document image provided, "
        "read and understand its content thoroughly, and generate FIVE multiple-choice questions that "
        "accurately reflect the key information, concepts, and facts in the document. "
        "Each question must have exactly four answer choices labeled A, B, C, D, with exactly one correct answer.\n\n"
        "Return ONLY a valid JSON object with the following structure:\n"
        "{\n"
        '  "title": "Quiz title based on document content",\n'
        '  "questions": [\n'
        "    {\n"
        '      "q": "Question text",\n'
        '      "choices": {"A": "Option A text", "B": "Option B text", "C": "Option C text", "D": "Option D text"},\n'
        '      "answer": "A"\n'
        "    },\n"
        "    ... 4 more questions ...\n"
        "  ]\n"
        "}\n\n"
        "Ensure all 5 questions are directly based on the document content. "
        "Do not include any explanations, notes, or text outside the JSON object."
    )
    
    user_prompt = "Please analyze this document image and create a 5-question multiple choice quiz based on its content."
    
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{img_base64}"
                        }
                    }
                ]
            }
        ],
        temperature=0.3,
        max_tokens=2000,
    )
    
    raw = resp.choices[0].message.content.strip()
    
    # Remove code fences if present
    if raw.startswith("```"):
        parts = raw.split("```")
        for part in parts:
            stripped = part.strip()
            if stripped.startswith("json"):
                stripped = stripped[4:].strip()
            if stripped.startswith("{"):
                raw = stripped
                break
    
    try:
        quiz = json.loads(raw)
        return quiz
    except json.JSONDecodeError:
        # Try finding JSON substring
        s = raw.find("{")
        e = raw.rfind("}")
        if s != -1 and e != -1:
            candidate = raw[s:e+1]
            try:
                quiz = json.loads(candidate)
                return quiz
            except Exception:
                pass
        raise RuntimeError(f"Failed to parse JSON from LLM response. Raw response:\n{raw}")

def run_quiz_interactive(quiz_json: dict):
    """Run the quiz interactively and display score"""
    title = quiz_json.get("title", "Quiz")
    questions = quiz_json.get("questions", [])
    
    if not questions:
        print("No questions found in the quiz JSON.")
        return
    
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}\n")
    
    correct = 0
    total = len(questions)
    
    print("Type A, B, C, or D and press Enter to answer each question.\n")
    
    for i, q in enumerate(questions, start=1):
        print(f"Question {i}/{total}:")
        print(f"{q.get('q')}\n")
        
        choices = q.get("choices", {})
        for letter in ["A", "B", "C", "D"]:
            if letter in choices:
                print(f"  {letter}. {choices[letter]}")
        
        print()
        ans = ""
        while True:
            ans = input("Your answer: ").strip().upper()
            if ans in ["A", "B", "C", "D"]:
                break
            print("Please answer with A, B, C, or D.")
        
        correct_answer = q.get("answer", "").upper()
        if ans == correct_answer:
            print("✓ Correct!\n")
            correct += 1
        else:
            print(f"✗ Incorrect. The correct answer is: {correct_answer}\n")
        
        if i < total:
            print("-" * 50 + "\n")
    
    print(f"{'='*50}")
    print(f"  Quiz Complete!")
    print(f"  Final Score: {correct}/{total} ({100*correct//total}%)")
    print(f"{'='*50}\n")

# ---------------- Main loop ----------------
def main_loop():
    print("\n" + "="*60)
    print("  📸 Camera-Based Quiz Generator")
    print("="*60)
    print("\nThis program will:")
    print("1. Capture an image from your camera")
    print("2. Send it to ChatGPT to analyze the content")
    print("3. Generate a 5-question quiz based on the document")
    print("4. Quiz you interactively and provide a score")
    print("\nPress Enter to capture, or type 'quit' to exit.\n")
    
    try:
        while True:
            cmd = input(">>> Press Enter to capture image (or 'quit' to exit): ").strip().lower()
            
            if cmd == "quit":
                print("\n👋 Goodbye!")
                break

            print("\n📷 Capturing image from camera...")
            try:
                img_bytes = capture_image_from_camera(save_path="captured.jpg")
                print("✓ Image captured and saved as 'captured.jpg'")
            except Exception as e:
                print(f"❌ Error capturing image: {e}")
                continue
            
            img_base64 = image_bytes_to_base64(img_bytes)
            
            print("\n⏳ Processing done, what would you like me to do next?")
            choice = input(">>> Type 'quiz me' to generate quiz, or anything else to continue: ").strip().lower()

            if choice == "quiz me":
                print("\n🤖 Sending image to ChatGPT and generating quiz...")
                print("   (This may take 10-20 seconds...)\n")
                try:
                    quiz_json = request_quiz_from_image(img_base64)
                    print("✓ Quiz generated successfully!\n")
                    run_quiz_interactive(quiz_json)
                except Exception as e:
                    print(f"❌ Failed to generate quiz: {e}")
                    continue
            else:
                print("Continuing...\n")

    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user. Exiting.")

if __name__ == "__main__":
    main_loop()