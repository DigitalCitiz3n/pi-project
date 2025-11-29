"""
camera_quiz_keyboard_audio.py

Runs continuously and waits for keyboard trigger (press Enter) to capture an image.
When triggered:
 - captures a single frame from the default camera using OpenCV
 - encodes it as a base64 data URI
 - sends it DIRECTLY to an LLM (vision-capable) to generate a quiz
 - asks user how many questions they want
 - reads questions aloud using text-to-speech
 - listens for voice responses and recognizes answers
 - allows "stop quiz" to end early
 - provides final score

Usage:
  python camera_quiz_keyboard_audio.py
Requirements:
  pip install openai opencv-python SpeechRecognition pyttsx3 pyaudio python-dotenv
Environment:
  Create a .env file with: OPENAI_API_KEY=your-api-key
"""

import os
import sys
import time
import base64
import json
import re
import threading

import cv2
from openai import OpenAI
import pyttsx3
import speech_recognition as sr
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ---------------- Configuration ----------------
MODEL_NAME = "gpt-4o-mini"   # Vision-capable model
CAMERA_INDEX = 0

# Get API key from environment variable
API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    print("ERROR: OPENAI_API_KEY not found in environment variables.")
    print("Please create a .env file with: OPENAI_API_KEY=your-api-key")
    sys.exit(1)

# ---------------- OpenAI client setup ----------------
client = OpenAI(api_key=API_KEY)

# ---------------- Speech Recognition setup ----------------
recognizer = sr.Recognizer()
microphone = sr.Microphone()

# Adjust for ambient noise on startup
print("Calibrating microphone for ambient noise... Please wait.")
with microphone as source:
    recognizer.adjust_for_ambient_noise(source, duration=2)
print("Calibration complete!\n")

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

# ---------------- Audio helpers ----------------
def speak(text: str):
    """Convert text to speech and play it - creates new engine each time for reliability"""
    print(f"🔊 Speaking: {text}")
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)  # Speed of speech
        engine.say(text)
        engine.runAndWait()
        engine.stop()
        del engine
    except Exception as e:
        print(f"TTS Error: {e}")
        print(f"Text was: {text}")

def listen_for_answer(timeout: int = 10) -> str:
    """Listen for user's voice input and return recognized text"""
    print("🎤 Listening for your answer...")
    
    with microphone as source:
        try:
            # Listen with timeout
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=5)
            print("Processing audio...")
            
            # Recognize speech using Google Speech Recognition
            text = recognizer.recognize_google(audio)
            print(f"✓ Heard: '{text}'")
            return text.strip()
            
        except sr.WaitTimeoutError:
            print("⏱️  No speech detected within timeout.")
            return ""
        except sr.UnknownValueError:
            print("❌ Could not understand audio.")
            return ""
        except sr.RequestError as e:
            print(f"❌ Speech recognition service error: {e}")
            return ""

def extract_answer_from_speech(speech_text: str) -> str:
    """Extract A, B, C, or D from spoken text, or detect 'stop quiz'"""
    speech_upper = speech_text.upper()
    
    # Check for stop command
    if "STOP" in speech_upper and "QUIZ" in speech_upper:
        return "STOP"
    
    # Direct letter match
    if speech_upper in ["A", "B", "C", "D"]:
        return speech_upper
    
    # Look for patterns like "answer is B", "I choose C", "option D", etc.
    patterns = [
        r'\b([ABCD])\b',  # Single letter surrounded by word boundaries
        r'ANSWER\s+(?:IS\s+)?([ABCD])',
        r'CHOOSE\s+(?:OPTION\s+)?([ABCD])',
        r'OPTION\s+([ABCD])',
        r'LETTER\s+([ABCD])',
        r'PICK\s+([ABCD])',
        r'SELECT\s+([ABCD])',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, speech_upper)
        if match:
            return match.group(1)
    
    return ""

# ---------------- LLM helper ----------------
def request_quiz_from_image(img_base64: str, num_questions: int = 5) -> dict:
    """Send image directly to LLM and request quiz generation"""
    system_prompt = (
        f"You are a skilled educational assistant. Your task is to analyze the document image provided, "
        f"read and understand its content thoroughly, and generate {num_questions} multiple-choice questions that "
        f"accurately reflect the key information, concepts, and facts in the document. "
        f"Each question must have exactly four answer choices labeled A, B, C, D, with exactly one correct answer.\n\n"
        f"Return ONLY a valid JSON object with the following structure:\n"
        "{\n"
        '  "title": "Quiz title based on document content",\n'
        '  "questions": [\n'
        "    {\n"
        '      "q": "Question text",\n'
        '      "choices": {"A": "Option A text", "B": "Option B text", "C": "Option C text", "D": "Option D text"},\n'
        '      "answer": "A"\n'
        "    },\n"
        f"    ... {num_questions - 1} more questions ...\n"
        "  ]\n"
        "}\n\n"
        f"IMPORTANT: Generate exactly {num_questions} questions, no more, no less.\n"
        f"Ensure all {num_questions} questions are directly based on the document content. "
        f"Do not include any explanations, notes, or text outside the JSON object."
    )
    
    user_prompt = f"Please analyze this document image and create a {num_questions}-question multiple choice quiz based on its content."
    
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
        max_tokens=4000,  # Increased for more questions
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

def run_quiz_interactive_audio(quiz_json: dict):
    """Run the quiz interactively with audio I/O and display score"""
    title = quiz_json.get("title", "Quiz")
    questions = quiz_json.get("questions", [])
    
    if not questions:
        print("No questions found in the quiz JSON.")
        speak("No questions found in the quiz.")
        return
    
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")
    
    speak(f"Starting quiz: {title}")
    time.sleep(0.5)  # Small pause
    speak("Please answer each question by saying the letter A, B, C, or D.")
    time.sleep(0.3)
    speak("You can say 'stop quiz' at any time to end the quiz early.")
    time.sleep(0.5)  # Small pause
    
    correct = 0
    total = len(questions)
    stopped_early = False
    
    for i, q in enumerate(questions, start=1):
        print(f"\n{'='*60}")
        print(f"Question {i}/{total}:")
        question_text = q.get('q', '')
        print(f"{question_text}\n")
        
        # Speak the question
        speak(f"Question {i}.")
        time.sleep(0.3)
        speak(question_text)
        time.sleep(0.5)
        
        choices = q.get("choices", {})
        
        # Speak all choices
        for letter in ["A", "B", "C", "D"]:
            if letter in choices:
                choice_text = choices[letter]
                print(f"  {letter}. {choice_text}")
                speak(f"Option {letter}.")
                time.sleep(0.2)
                speak(choice_text)
                time.sleep(0.3)
        
        print()
        time.sleep(0.5)  # Pause before listening
        
        # Get answer via voice
        answer_received = False
        attempts = 0
        max_attempts = 3
        
        while not answer_received and attempts < max_attempts:
            attempts += 1
            
            # Listen for answer
            spoken_text = listen_for_answer(timeout=15)
            
            if spoken_text:
                # Extract answer from speech
                ans = extract_answer_from_speech(spoken_text)
                
                # Check for stop command
                if ans == "STOP":
                    print("\n🛑 Stop quiz command detected.")
                    speak("Stopping quiz now.")
                    stopped_early = True
                    total = i - 1  # Adjust total to questions actually answered
                    break
                
                if ans in ["A", "B", "C", "D"]:
                    answer_received = True
                    print(f"✓ Answer registered: {ans}\n")
                    
                    correct_answer = q.get("answer", "").upper()
                    if ans == correct_answer:
                        speak("Correct!")
                        print("✓ Correct!\n")
                        correct += 1
                    else:
                        speak(f"Incorrect. The correct answer is {correct_answer}")
                        print(f"✗ Incorrect. The correct answer is: {correct_answer}\n")
                    
                    time.sleep(0.5)  # Pause before next question
                else:
                    print("❌ Could not detect a valid answer (A, B, C, or D) in your response.")
                    if attempts < max_attempts:
                        speak("I didn't catch that. Please say A, B, C, or D.")
            else:
                if attempts < max_attempts:
                    speak("I didn't hear anything. Please try again.")
        
        # Check if stopped early
        if stopped_early:
            break
        
        # Fallback to keyboard if voice fails
        if not answer_received:
            print("\n⌨️  Voice input failed. Falling back to keyboard input.")
            speak("Please type your answer using the keyboard.")
            
            ans = ""
            while True:
                ans = input("Type your answer (A/B/C/D or 'stop' to end quiz): ").strip().upper()
                if ans == "STOP":
                    print("\n🛑 Stop quiz command detected.")
                    speak("Stopping quiz now.")
                    stopped_early = True
                    total = i - 1  # Adjust total to questions actually answered
                    break
                if ans in ["A", "B", "C", "D"]:
                    break
                print("Please answer with A, B, C, D, or 'stop'.")
            
            if stopped_early:
                break
            
            correct_answer = q.get("answer", "").upper()
            if ans == correct_answer:
                speak("Correct!")
                print("✓ Correct!\n")
                correct += 1
            else:
                speak(f"Incorrect. The correct answer is {correct_answer}")
                print(f"✗ Incorrect. The correct answer is: {correct_answer}\n")
            
            time.sleep(0.5)  # Pause before next question
    
    # Final score
    if total > 0:
        percentage = (100 * correct) // total
    else:
        percentage = 0
    
    print(f"\n{'='*60}")
    print(f"  Quiz Complete!")
    if stopped_early:
        print(f"  (Stopped early)")
    print(f"  Final Score: {correct}/{total} ({percentage}%)")
    print(f"{'='*60}\n")
    
    speak(f"Quiz complete!")
    time.sleep(0.3)
    if total > 0:
        speak(f"Your final score is {correct} out of {total}.")
        time.sleep(0.3)
        speak(f"That's {percentage} percent.")
    else:
        speak("No questions were answered.")

def get_number_of_questions():
    """Ask user how many questions they want"""
    speak("How many questions do you want in your quiz?")
    print("\n❓ How many questions do you want in your quiz?")
    
    while True:
        try:
            num_input = input("Enter a number (1-20): ").strip()
            num_questions = int(num_input)
            
            if 1 <= num_questions <= 20:
                speak(f"Generating {num_questions} questions.")
                return num_questions
            else:
                print("Please enter a number between 1 and 20.")
                speak("Please choose a number between 1 and 20.")
        except ValueError:
            print("Invalid input. Please enter a number.")
            speak("Invalid input. Please enter a number.")

# ---------------- Main loop ----------------
def main_loop():
    print("\n" + "="*60)
    print("  📸 🎤 Camera-Based Audio Quiz Generator")
    print("="*60)
    print("\nThis program will:")
    print("1. Capture an image from your camera")
    print("2. Ask how many questions you want")
    print("3. Send image to ChatGPT to analyze the content")
    print("4. Generate a custom-length quiz based on the document")
    print("5. Read questions aloud and listen for your voice answers")
    print("6. Allow you to say 'stop quiz' to end early")
    print("7. Provide a final score")
    print("\nPress Enter to capture, or type 'quit' to exit.\n")
    
    try:
        while True:
            cmd = input(">>> Press Enter to capture image (or 'quit' to exit): ").strip().lower()
            
            if cmd == "quit":
                print("\n👋 Goodbye!")
                speak("Goodbye!")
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
            speak("Processing done. What would you like me to do next?")
            choice = input(">>> Type 'quiz me' to generate quiz, or anything else to continue: ").strip().lower()

            if choice == "quiz me":
                # Ask for number of questions
                num_questions = get_number_of_questions()
                
                print(f"\n🤖 Sending image to ChatGPT and generating {num_questions}-question quiz...")
                speak(f"Generating {num_questions} question quiz. Please wait.")
                print("   (This may take 10-30 seconds depending on quiz length...)\n")
                try:
                    quiz_json = request_quiz_from_image(img_base64, num_questions)
                    print("✓ Quiz generated successfully!\n")
                    speak("Quiz generated successfully!")
                    time.sleep(0.5)
                    run_quiz_interactive_audio(quiz_json)
                except Exception as e:
                    print(f"❌ Failed to generate quiz: {e}")
                    speak("Failed to generate quiz. Please try again.")
                    continue
            else:
                print("Continuing...\n")

    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user. Exiting.")
        speak("Interrupted. Goodbye!")

if __name__ == "__main__":
    main_loop()