from TTS.api import TTS
import os

# 1. Load the TTS model (this will use the one you've already installed)
tts = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC", progress_bar=False, gpu=False)

# 2. Create list of questions
questions = [
    "Tell me about yourself.",
    "Why are you interested in this role?",
    "What are your strengths?",
    "Where do you see yourself in five years?",
    "Do you have any questions for us?"
]

# 3. Create 'outputs' folder if not exists
os.makedirs("outputs", exist_ok=True)

# 4. Loop through each question and save as separate audio
for idx, question in enumerate(questions, start=1):
    filename = f"outputs/question_{idx}.wav"
    print(f"Saving: {filename}")
    tts.tts_to_file(text=question, file_path=filename)

print("✅ All questions converted to speech!")
