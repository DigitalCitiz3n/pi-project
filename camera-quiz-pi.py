"""
camera_quiz_raspberry_pi.py

Optimized for Raspberry Pi 5 with USB camera and microphone.
Voice-controlled document scanner with quiz generation, summarization, and math solving.

Usage:
  python camera_quiz_raspberry_pi.py
Requirements:
  See requirements.txt
Environment:
  Create a .env file with: OPENAI_API_KEY=your-api-key
"""

import os
import sys
import time
import base64
import json
import re

import cv2
from openai import OpenAI
import pyttsx3
import speech_recognition as sr
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ---------------- Configuration ----------------
MODEL_NAME = "gpt-4o-mini"   # Vision-capable model
CAMERA_INDEX = 0  # Change to 1, 2, etc. if your USB camera is on a different index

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
    """Capture image from USB camera and return as bytes"""
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}.")
    
    # Set resolution (optional - adjust based on your camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    time.sleep(0.5)  # Warm up camera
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
def speak(text: str, rate: int = 180):
    """Convert text to speech and play it - optimized for Raspberry Pi with MALE voice"""
    print(f"?? Speaking: {text}")
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', rate)  # Speed of speech (default 180, faster for quiz)
        
        # Set MALE voice
        voices = engine.getProperty('voices')
        # Try to find male voice (usually index 0)
        for voice in voices:
            if hasattr(voice, 'gender'):
                if "male" in voice.name.lower() and "female" not in voice.name.lower():
                    engine.setProperty('voice', voice.id)
                    break
                elif "m" in voice.gender.lower() and "f" not in voice.gender.lower():
                    engine.setProperty('voice', voice.id)
                    break
            elif "male" in voice.name.lower() and "female" not in voice.name.lower():
                engine.setProperty('voice', voice.id)
                break
        else:
            # Fallback: use first voice (usually male on most systems)
            if len(voices) > 0:
                engine.setProperty('voice', voices[0].id)
        
        engine.say(text)
        engine.runAndWait()
        engine.stop()
        del engine
    except Exception as e:
        print(f"TTS Error: {e}")
        print(f"Text was: {text}")

def listen_for_voice_input(timeout: int = 10, prompt: str = "Listening...") -> str:
    """Listen for user's voice input and return recognized text"""
    print(f"?? {prompt}")
    
    with microphone as source:
        try:
            # Listen with timeout
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=10)
            print("Processing audio...")
            
            # Recognize speech using Google Speech Recognition
            text = recognizer.recognize_google(audio)
            print(f"? Heard: '{text}'")
            return text.strip()
            
        except sr.WaitTimeoutError:
            print("??  No speech detected within timeout.")
            return ""
        except sr.UnknownValueError:
            print("? Could not understand audio.")
            return ""
        except sr.RequestError as e:
            print(f"? Speech recognition service error: {e}")
            return ""

def wait_for_camera_mode_or_quit():
    """Wait for user to say 'camera mode' or 'quit'"""
    speak("Say 'camera mode' to scan another document, or say 'quit' to exit the program.")
    print("\n?? Say 'camera mode' to scan another document, or 'quit' to exit...")
    
    while True:
        spoken_text = listen_for_voice_input(timeout=30, prompt="Waiting for 'camera mode' or 'quit'...")
        
        if spoken_text:
            spoken_upper = spoken_text.upper()
            
            if "CAMERA" in spoken_upper and "MODE" in spoken_upper:
                print("? Command: Camera Mode")
                return "camera"
            
            if "QUIT" in spoken_upper or "EXIT" in spoken_upper or "STOP" in spoken_upper:
                print("? Command: Quit")
                return "quit"
            
            print("? Please say 'camera mode' or 'quit'.")
            speak("Please say 'camera mode' or 'quit'.")
        else:
            speak("I didn't hear anything. Please say 'camera mode' or 'quit'.")

def wait_for_ready_command():
    """Wait for user to say 'ready' to capture image"""
    speak("Put your document in front of the camera, and when you're done, say 'ready'.")
    print("\n?? Put your document in front of the camera...")
    print("?? Say 'ready' when you're done positioning the document...")
    
    while True:
        spoken_text = listen_for_voice_input(timeout=60, prompt="Waiting for 'ready'...")
        
        if spoken_text:
            spoken_upper = spoken_text.upper()
            
            if "READY" in spoken_upper or "GO" in spoken_upper or "DONE" in spoken_upper:
                print("? Command: Ready")
                return True
            
            print("? Please say 'ready' when you're done positioning the document.")
            speak("Please say 'ready' when your document is in position.")
        else:
            speak("I didn't hear anything. Say 'ready' when your document is positioned.")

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
        r'\b([ABCD])\b',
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

def extract_number_from_speech(speech_text: str) -> int:
    """Extract a number from spoken text"""
    numbers_map = {
        "ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5,
        "SIX": 6, "SEVEN": 7, "EIGHT": 8, "NINE": 9, "TEN": 10,
        "ELEVEN": 11, "TWELVE": 12, "THIRTEEN": 13, "FOURTEEN": 14, "FIFTEEN": 15,
        "SIXTEEN": 16, "SEVENTEEN": 17, "EIGHTEEN": 18, "NINETEEN": 19, "TWENTY": 20
    }
    
    speech_upper = speech_text.upper()
    
    # Check for word numbers
    for word, num in numbers_map.items():
        if word in speech_upper:
            return num
    
    # Check for digit patterns
    digit_match = re.search(r'\b(\d+)\b', speech_text)
    if digit_match:
        num = int(digit_match.group(1))
        if 1 <= num <= 20:
            return num
    
    return 0

# ---------------- LLM helpers ----------------
def solve_math_from_image(img_base64: str) -> dict:
    """Send image to LLM and request to solve math problems or indicate if not applicable"""
    system_prompt = (
        "You are a helpful mathematical problem-solving assistant. Your task is to analyze "
        "the document image provided and determine if it contains mathematical problems that need solving.\n\n"
        "If the document contains math problems:\n"
        "- Solve all mathematical problems step-by-step\n"
        "- Show your work clearly\n"
        "- Provide final answers\n"
        "- Return a JSON object: {\"has_math\": true, \"solution\": \"detailed solution with steps\"}\n\n"
        "If the document does NOT contain mathematical problems or equations:\n"
        "- Return a JSON object: {\"has_math\": false, \"solution\": \"This function is not available\"}\n\n"
        "A document has math if it contains: equations, numerical problems, word problems requiring calculation, "
        "geometry problems, algebra, calculus, statistics problems, etc.\n\n"
        "Return ONLY valid JSON with no additional text."
    )
    
    user_prompt = "Please analyze this document image and solve any mathematical problems present, or indicate if this function is not applicable."
    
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
        temperature=0.2,
        max_tokens=2000,
    )
    
    raw = resp.choices[0].message.content.strip()
    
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
        result = json.loads(raw)
        return result
    except json.JSONDecodeError:
        s = raw.find("{")
        e = raw.rfind("}")
        if s != -1 and e != -1:
            candidate = raw[s:e+1]
            try:
                result = json.loads(candidate)
                return result
            except Exception:
                pass
        return {"has_math": False, "solution": "This function is not available"}

def summarize_document_from_image(img_base64: str) -> str:
    """Send image to LLM and request document summary"""
    system_prompt = (
        "You are a helpful document analysis assistant. Your task is to carefully analyze "
        "the document image provided and create a clear, concise summary of its main content, "
        "key points, and important information. Provide the summary in a natural, well-structured format."
    )
    
    user_prompt = "Please analyze this document image and provide a comprehensive summary of its content."
    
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
        max_tokens=1500,
    )
    
    summary = resp.choices[0].message.content.strip()
    return summary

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
        max_tokens=4000,
    )
    
    raw = resp.choices[0].message.content.strip()
    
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
    """Run the quiz interactively with audio I/O and display score - FASTER reading"""
    title = quiz_json.get("title", "Quiz")
    questions = quiz_json.get("questions", [])
    
    if not questions:
        print("No questions found in the quiz JSON.")
        speak("No questions found in the quiz.", rate=180)
        return
    
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")
    
    speak(f"Starting quiz: {title}", rate=200)  # Faster intro
    time.sleep(0.3)  # Reduced pause
    speak("Please answer each question by saying the letter A, B, C, or D.", rate=200)
    time.sleep(0.2)  # Reduced pause
    speak("You can say 'stop quiz' at any time to end the quiz early.", rate=200)
    time.sleep(0.3)  # Reduced pause
    
    correct = 0
    total = len(questions)
    stopped_early = False
    
    for i, q in enumerate(questions, start=1):
        print(f"\n{'='*60}")
        print(f"Question {i}/{total}:")
        question_text = q.get('q', '')
        print(f"{question_text}\n")
        
        speak(f"Question {i}.", rate=210)  # Faster
        time.sleep(0.2)  # Reduced pause
        speak(question_text, rate=210)  # Faster question reading
        time.sleep(0.3)  # Reduced pause
        
        choices = q.get("choices", {})
        
        for letter in ["A", "B", "C", "D"]:
            if letter in choices:
                choice_text = choices[letter]
                print(f"  {letter}. {choice_text}")
                speak(f"Option {letter}.", rate=210)  # Faster
                time.sleep(0.1)  # Reduced pause
                speak(choice_text, rate=210)  # Faster option reading
                time.sleep(0.2)  # Reduced pause
        
        print()
        time.sleep(0.3)  # Reduced pause
        
        answer_received = False
        attempts = 0
        max_attempts = 3
        
        while not answer_received and attempts < max_attempts:
            attempts += 1
            
            spoken_text = listen_for_voice_input(timeout=15, prompt="Listening for your answer...")
            
            if spoken_text:
                ans = extract_answer_from_speech(spoken_text)
                
                if ans == "STOP":
                    print("\n?? Stop quiz command detected.")
                    speak("Stopping quiz now.", rate=200)
                    stopped_early = True
                    total = i - 1
                    break
                
                if ans in ["A", "B", "C", "D"]:
                    answer_received = True
                    print(f"? Answer registered: {ans}\n")
                    
                    correct_answer = q.get("answer", "").upper()
                    if ans == correct_answer:
                        speak("Correct!", rate=200)
                        print("? Correct!\n")
                        correct += 1
                    else:
                        speak(f"Incorrect. The correct answer is {correct_answer}", rate=200)
                        print(f"? Incorrect. The correct answer is: {correct_answer}\n")
                    
                    time.sleep(0.3)  # Reduced pause
                else:
                    print("? Could not detect a valid answer (A, B, C, or D) in your response.")
                    if attempts < max_attempts:
                        speak("I didn't catch that. Please say A, B, C, or D.", rate=200)
            else:
                if attempts < max_attempts:
                    speak("I didn't hear anything. Please try again.", rate=200)
        
        if stopped_early:
            break
        
        if not answer_received:
            print("\n??  Voice input failed. Falling back to keyboard input.")
            speak("Please type your answer using the keyboard.", rate=180)
            
            ans = ""
            while True:
                ans = input("Type your answer (A/B/C/D or 'stop' to end quiz): ").strip().upper()
                if ans == "STOP":
                    print("\n?? Stop quiz command detected.")
                    speak("Stopping quiz now.", rate=180)
                    stopped_early = True
                    total = i - 1
                    break
                if ans in ["A", "B", "C", "D"]:
                    break
                print("Please answer with A, B, C, D, or 'stop'.")
            
            if stopped_early:
                break
            
            correct_answer = q.get("answer", "").upper()
            if ans == correct_answer:
                speak("Correct!", rate=200)
                print("? Correct!\n")
                correct += 1
            else:
                speak(f"Incorrect. The correct answer is {correct_answer}", rate=200)
                print(f"? Incorrect. The correct answer is: {correct_answer}\n")
            
            time.sleep(0.3)  # Reduced pause
    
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
    
    speak(f"Quiz complete!", rate=200)
    time.sleep(0.2)  # Reduced pause
    if total > 0:
        speak(f"Your final score is {correct} out of {total}.", rate=200)
        time.sleep(0.2)  # Reduced pause
        speak(f"That's {percentage} percent.", rate=200)
    else:
        speak("No questions were answered.", rate=180)

def get_number_of_questions_voice():
    """Ask user how many questions they want via voice"""
    speak("How many questions do you want in your quiz? Please say a number between 1 and 20.", rate=180)
    print("\n? How many questions do you want in your quiz?")
    print("   Say a number between 1 and 20...")
    
    attempts = 0
    max_attempts = 3
    
    while attempts < max_attempts:
        attempts += 1
        
        spoken_text = listen_for_voice_input(timeout=15, prompt="Listening for number of questions...")
        
        if spoken_text:
            num_questions = extract_number_from_speech(spoken_text)
            
            if 1 <= num_questions <= 20:
                print(f"? Generating {num_questions} questions")
                speak(f"Great! Generating {num_questions} questions.", rate=180)
                return num_questions
            else:
                print("? Invalid number. Please say a number between 1 and 20.")
                if attempts < max_attempts:
                    speak("Please say a number between 1 and 20.", rate=180)
        else:
            if attempts < max_attempts:
                speak("I didn't hear anything. Please say a number.", rate=180)
    
    print("\n??  Voice input failed. Falling back to keyboard input.")
    speak("Please type the number of questions using your keyboard.", rate=180)
    
    while True:
        try:
            num_input = input("Enter a number (1-20): ").strip()
            num_questions = int(num_input)
            
            if 1 <= num_questions <= 20:
                speak(f"Generating {num_questions} questions.", rate=180)
                return num_questions
            else:
                print("Please enter a number between 1 and 20.")
                speak("Please choose a number between 1 and 20.", rate=180)
        except ValueError:
            print("Invalid input. Please enter a number.")
            speak("Invalid input. Please enter a number.", rate=180)

def get_user_action_voice():
    """Get user action via voice: quiz me, summarize, solve, or continue"""
    speak("What would you like me to do? Say 'quiz me' to start a quiz, 'summarize the document' for a summary, or 'solve' to solve math problems.", rate=180)
    print("\n?? What would you like me to do?")
    print("   Options:")
    print("   - Say 'quiz me' to start a quiz")
    print("   - Say 'summarize the document' for a summary")
    print("   - Say 'solve' to solve math problems")
    print("   - Say anything else to continue")
    
    attempts = 0
    max_attempts = 3
    
    while attempts < max_attempts:
        attempts += 1
        
        spoken_text = listen_for_voice_input(timeout=20, prompt="Listening for your command...")
        
        if spoken_text:
            spoken_upper = spoken_text.upper()
            
            if "QUIZ" in spoken_upper and "ME" in spoken_upper:
                print("? Command: Start Quiz")
                return "quiz"
            
            if "SUMMARIZE" in spoken_upper or "SUMMARY" in spoken_upper:
                print("? Command: Summarize Document")
                return "summarize"
            
            if "SOLVE" in spoken_upper or "MATH" in spoken_upper:
                print("? Command: Solve Math Problems")
                return "solve"
            
            print("? Command: Continue")
            return "continue"
        else:
            if attempts < max_attempts:
                speak("I didn't hear anything. Please try again.", rate=180)
    
    print("\n??  Voice input failed. Falling back to keyboard input.")
    speak("Please type your command using the keyboard.", rate=180)
    
    choice = input(">>> Type 'quiz me', 'summarize', 'solve', or anything else to continue: ").strip().lower()
    
    if "quiz" in choice:
        return "quiz"
    elif "summarize" in choice or "summary" in choice:
        return "summarize"
    elif "solve" in choice or "math" in choice:
        return "solve"
    else:
        return "continue"

# ---------------- Main loop ----------------
def main_loop():
    print("\n" + "="*60)
    print("  ?? ?? Raspberry Pi Document Scanner & Quiz Generator")
    print("="*60)
    print("\nThis program will:")
    print("1. Wait for you to say 'camera mode'")
    print("2. Ask you to position your document")
    print("3. Wait for you to say 'ready' to capture")
    print("4. Listen for voice commands:")
    print("   - 'Quiz me' - Generate and take a quiz")
    print("   - 'Summarize the document' - Get a summary")
    print("   - 'Solve' - Solve math problems (if present)")
    print("5. For quizzes: Ask how many questions (via voice)")
    print("6. Read questions aloud and listen for answers")
    print("7. Say 'camera mode' to continue or 'quit' to exit\n")
    
    speak("Welcome! Say 'camera mode' when you're ready to scan a document.", rate=180)
    
    try:
        while True:
            # Wait for "camera mode" voice command
            print("\n?? Say 'camera mode' to scan a document, or 'quit' to exit...")
            
            while True:
                spoken_text = listen_for_voice_input(timeout=30, prompt="Waiting for 'camera mode' or 'quit'...")
                
                if spoken_text:
                    spoken_upper = spoken_text.upper()
                    
                    if "CAMERA" in spoken_upper and "MODE" in spoken_upper:
                        print("? Command: Camera Mode")
                        break
                    
                    if "QUIT" in spoken_upper or "EXIT" in spoken_upper or "STOP" in spoken_upper:
                        print("\n?? Goodbye!")
                        speak("Goodbye!", rate=180)
                        return
                    
                    print("? Please say 'camera mode' or 'quit'.")
                    speak("Please say 'camera mode' or 'quit'.", rate=180)
                else:
                    speak("I didn't hear anything. Please say 'camera mode' or 'quit'.", rate=180)
            
            # Wait for document to be positioned
            wait_for_ready_command()
            
            print("\n?? Capturing image from camera...")
            speak("Capturing image now.", rate=180)
            time.sleep(0.5)  # Brief pause before capture
            
            try:
                img_bytes = capture_image_from_camera(save_path="captured.jpg")
                print("? Image captured and saved as 'captured.jpg'")
                speak("Image captured successfully.", rate=180)
            except Exception as e:
                print(f"? Error capturing image: {e}")
                speak("Error capturing image. Please try again.", rate=180)
                continue
            
            img_base64 = image_bytes_to_base64(img_bytes)
            
            print("\n? Processing done!")
            speak("Processing done.", rate=180)
            time.sleep(0.3)
            
            # Get user action via voice
            action = get_user_action_voice()
            
            if action == "quiz":
                num_questions = get_number_of_questions_voice()
                
                print(f"\n?? Sending image to ChatGPT and generating {num_questions}-question quiz...")
                speak(f"Generating quiz. Please wait.", rate=180)
                print("   (This may take 10-30 seconds depending on quiz length...)\n")
                try:
                    quiz_json = request_quiz_from_image(img_base64, num_questions)
                    print("? Quiz generated successfully!\n")
                    speak("Quiz generated successfully!", rate=180)
                    time.sleep(0.3)
                    run_quiz_interactive_audio(quiz_json)
                except Exception as e:
                    print(f"? Failed to generate quiz: {e}")
                    speak("Failed to generate quiz. Please try again.", rate=180)
                    continue
                    
            elif action == "summarize":
                print("\n?? Sending image to ChatGPT for document summary...")
                speak("Generating summary. Please wait.", rate=180)
                print("   (This may take 10-20 seconds...)\n")
                try:
                    summary = summarize_document_from_image(img_base64)
                    print("? Summary generated successfully!\n")
                    print("="*60)
                    print("DOCUMENT SUMMARY:")
                    print("="*60)
                    print(summary)
                    print("="*60 + "\n")
                    
                    speak("Summary complete. Here is the document summary.", rate=180)
                    time.sleep(0.5)
                    speak(summary, rate=180)
                    
                except Exception as e:
                    print(f"? Failed to generate summary: {e}")
                    speak("Failed to generate summary. Please try again.", rate=180)
                    continue
                    
            elif action == "solve":
                print("\n?? Sending image to ChatGPT to solve math problems...")
                speak("Analyzing document for math problems. Please wait.", rate=180)
                print("   (This may take 10-20 seconds...)\n")
                try:
                    result = solve_math_from_image(img_base64)
                    
                    if result.get("has_math", False):
                        solution = result.get("solution", "")
                        print("? Math solution generated successfully!\n")
                        print("="*60)
                        print("SOLUTION:")
                        print("="*60)
                        print(solution)
                        print("="*60 + "\n")
                        
                        speak("Solution complete. Here is the step-by-step solution.", rate=180)
                        time.sleep(0.5)
                        speak(solution, rate=180)
                    else:
                        print("? This function is not available")
                        print("   (No mathematical content detected in the document)\n")
                        speak("This function is not available. No mathematical content was detected in the document.", rate=180)
                    
                except Exception as e:
                    print(f"? Failed to solve problems: {e}")
                    speak("Failed to analyze the document. Please try again.", rate=180)
                    continue
            else:
                print("Continuing...\n")
            
            # Ask for next action
            next_action = wait_for_camera_mode_or_quit()
            if next_action == "quit":
                print("\n?? Goodbye!")
                speak("Goodbye!", rate=180)
                break

    except KeyboardInterrupt:
        print("\n\n??  Interrupted by user. Exiting.")
        speak("Interrupted. Goodbye!", rate=180)

if __name__ == "__main__":
    main_loop()