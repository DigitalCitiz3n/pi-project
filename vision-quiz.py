"""
camera_quiz.py

Runs continuously, listens for trigger ("get ready") via microphone OR press Enter to trigger (keyboard fallback).
When triggered:
 - captures a single frame from the default camera using OpenCV
 - encodes it as a base64 data URI
 - sends it to an LLM (vision-capable) to extract text (no OCR libs)
 - asks the user: "Processing done, what would you like me to do next?"
 - if user types "quiz me", requests 5 MCQs (A-D) from the LLM, runs interactive quiz, scores.

Usage:
  python camera_quiz.py
Requirements:
  pip install openai opencv-python numpy
  (optional) pip install SpeechRecognition pyaudio
Environment:
  set OPENAI_API_KEY to your OpenAI/compatible provider API key
Notes:
  - Adjust MODEL_NAME to a vision-capable model available to you.
  - For Raspberry Pi, see docs below for installing OpenCV / enabling camera.
"""

import os
import sys
import time
import base64
import json
import threading
from typing import Optional

import cv2
import openai

# Optional: voice trigger packages (import only if available)
VOICE_TRIGGER_AVAILABLE = True
try:
    import speech_recognition as sr
except Exception:
    VOICE_TRIGGER_AVAILABLE = False

# ---------------- Configuration ----------------
MODEL_NAME = "gpt-4o-mini-vision"   # Replace with your vision-capable model name
API_KEY_ENVVAR = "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"

# How long to wait after trigger before capturing (seconds)
CAPTURE_DELAY = 0.5

# OpenCV camera index (0 usually default). On Pi you may need 0 or 1.
CAMERA_INDEX = 0

# ---------------- OpenAI client setup ----------------
openai_api_key = API_KEY_ENVVAR
if not openai_api_key:
    print(f"ERROR: environment variable {API_KEY_ENVVAR} is not set.")
    print("Set it and re-run the script.")
    sys.exit(1)

openai.api_key = openai_api_key

# ---------------- Camera capture ----------------
def capture_image_from_camera(save_path: Optional[str] = None):
    """
    Capture a single frame from the camera and return image bytes (jpeg).
    If save_path provided saves the jpeg file.
    """
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}.")
    # Warm up camera a bit
    time.sleep(0.2)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError("Failed to capture image from camera.")
    # Encode to JPEG bytes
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
    """
    Send the image data URI to the LLM and ask to extract only the text.
    """
    system_prompt = (
        "You are a document text-extraction assistant. When given an image (as a data URI) "
        "that contains a scan/photo of a paper, extract and return ONLY the text content in "
        "plain text format. Do not add commentary, summaries, or extra markup."
    )
    user_prompt = "Here is the document image. Please extract the textual content, preserving line breaks where reasonable. Return only the extracted text.\n\n" + data_uri

    # Using ChatCompletion API style request
    resp = openai.ChatCompletion.create(
        model=MODEL_NAME,
        messages=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":user_prompt}
        ],
        temperature=0.0,
        max_tokens=3000,
    )
    text = resp["choices"][0]["message"]["content"].strip()
    return text

def request_quiz_json_from_llm(document_text: str) -> dict:
    system_prompt = (
        "You are a helpful quiz generator. Produce FIVE multiple-choice questions based on the "
        "document provided. Each question must have exactly four choices labeled A, B, C, D, "
        "and exactly one correct answer. Return ONLY a JSON object (no explanatory text) with the "
        "fields: title (optional), questions (list). Each question item must have q, choices (object), and answer (single letter)."
    )
    user_prompt = "Document text:\n\n" + document_text + "\n\nNow create the quiz JSON as requested above."

    resp = openai.ChatCompletion.create(
        model=MODEL_NAME,
        messages=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":user_prompt}
        ],
        temperature=0.25,
        max_tokens=1000,
    )
    raw = resp["choices"][0]["message"]["content"].strip()
    # strip code fences if present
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
        # fallback: raise with raw shown for debugging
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
    print(f"Quiz finished. Score: {correct} / {total}")

# ---------------- Trigger detection ----------------
def voice_listener_trigger(trigger_phrase="get ready", timeout=None):
    """
    Listen once and return True if trigger phrase detected.
    Uses speech_recognition with Google Web Speech API (requires Internet).
    """
    if not VOICE_TRIGGER_AVAILABLE:
        raise RuntimeError("SpeechRecognition package not available.")
    r = sr.Recognizer()
    mic = sr.Microphone()
    print("Listening for trigger phrase (voice)... Speak now.")
    with mic as source:
        r.adjust_for_ambient_noise(source, duration=0.6)
        try:
            audio = r.listen(source, timeout=timeout or 5, phrase_time_limit=4)
        except sr.WaitTimeoutError:
            print("No speech detected (timeout).")
            return False
    try:
        text = r.recognize_google(audio)
        print("Heard:", text)
        return trigger_phrase.lower() in text.lower()
    except sr.UnknownValueError:
        print("Could not understand audio.")
        return False
    except sr.RequestError as e:
        print("Speech recognition failed (API error):", e)
        return False

# ---------------- Main loop ----------------
def main_loop():
    print("=== Camera Quiz Service ===")
    print("Options:")
    if VOICE_TRIGGER_AVAILABLE:
        print(" - Say 'get ready' to trigger (voice).")
    else:
        print(" - Voice trigger not available. Install SpeechRecognition and PyAudio if you'd like voice support.")
    print(" - Or press Enter (keyboard) to trigger a capture.")
    print(" - Type 'quit' and press Enter to stop.\n")

    try:
        while True:
            if VOICE_TRIGGER_AVAILABLE:
                # We'll offer user choice: try voice (non-blocking / short) then fallback to keyboard
                print("Listening for trigger... (or press Enter to use keyboard trigger)")
                # Start a small thread to listen so user can press Enter to use keyboard trigger.
                triggered = False
                voice_thread_result = {"hit": False}
                def try_voice():
                    try:
                        if voice_listener_trigger():
                            voice_thread_result["hit"] = True
                    except Exception as e:
                        print("Voice trigger error:", e)
                t = threading.Thread(target=try_voice, daemon=True)
                t.start()
                # Wait for either Enter or the voice thread to set result
                while t.is_alive():
                    if sys.stdin in select_readable():
                        # user pressed Enter/keyed input
                        line = sys.stdin.readline().strip()
                        if line.lower() == "quit":
                            print("Stopping.")
                            return
                        if line != "":
                            # if typed something not empty treat as trigger
                            print("Keyboard trigger received.")
                        else:
                            print("Keyboard trigger (empty line) received.")
                        triggered = True
                        break
                    time.sleep(0.1)
                if voice_thread_result.get("hit"):
                    print("Voice trigger detected.")
                    triggered = True
                # If not triggered, loop again
                if not triggered:
                    continue
            else:
                # Simple keyboard trigger mode
                cmd = input("Press Enter to capture, or type 'quit' to stop: ").strip().lower()
                if cmd == "quit":
                    print("Stopping.")
                    return
                # any Enter triggers
                triggered = True

            # small delay to let user prepare
            time.sleep(CAPTURE_DELAY)
            print("Capturing image...")
            try:
                img_bytes = capture_image_from_camera(save_path="captured.jpg")
            except Exception as e:
                print("Error capturing image:", e)
                continue
            print("Image captured and saved as captured.jpg")
            data_uri = image_bytes_to_data_uri(img_bytes, ext="jpeg")
            print("Sending image to LLM for text extraction... (this may take a few seconds)")
            try:
                extracted_text = extract_text_from_image_with_llm(data_uri)
            except Exception as e:
                print("Error extracting text from image via LLM:", e)
                continue
            # Save extracted text
            with open("extracted_text.txt", "w", encoding="utf-8") as f:
                f.write(extracted_text)
            print("\nProcessing done, what would you like me to do next? (type 'quiz me' to start a quiz, 'show' to display text, or anything else to continue listening)")
            choice = input("> ").strip().lower()
            if choice in ("show", "print", "display"):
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
                print("Continuing to listen...\n")
    except KeyboardInterrupt:
        print("Interrupted by user. Exiting.")
        return

# ---------------- Helpers for non-blocking console read ----------------
def select_readable(timeout=0.01):
    """
    Return a list-like we can poll to see if stdin is readable.
    Works cross-platform:
     - On Unix, use select.select
     - On Windows, sys.stdin is not selectable; emulate by returning empty list always,
       meaning keyboard fallback will block on input() in other branches.
    We provide a small wrapper used to poll for Enter-press while voice thread listens.
    """
    try:
        import select
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        return r
    except Exception:
        # Windows (or other) - not selectable - return empty so code uses blocking input elsewhere
        return []

if __name__ == "__main__":
    main_loop()
