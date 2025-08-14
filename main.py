import json
import logging
import re
from typing import List, Optional
import uuid
import time

import boto3
from fastapi import FastAPI, APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import PyPDF2
from docx import Document

# FastAPI app
app = FastAPI(
    title="Interview Question Generator and Evaluator (Mistral)",
    description="Uses AWS Bedrock Mistral for generating and evaluating interview questions",
    version="1.3.0"
)

router = APIRouter(prefix="/api/v1")

# Logging
logging.basicConfig(
    level=logging.INFO,
    filename="mistral_app.log",
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Bedrock client
BEDROCK_MODEL_ID = "mistral.mistral-7b-instruct-v0:2"
bedrock = boto3.client(service_name="bedrock-runtime", region_name="ap-south-1")

# Difficulty models
class DifficultyParams(BaseModel):
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int = 50

class InterviewResponse(BaseModel):
    generated_questions: List[str]

DIFFICULTY_MAPPING = {
    1: DifficultyParams(max_tokens=256, temperature=0.5, top_p=0.7),
    2: DifficultyParams(max_tokens=512, temperature=0.7, top_p=0.9),
    3: DifficultyParams(max_tokens=768, temperature=0.9, top_p=1.0)
}




######################################################################
############### Interview generation Endpoint  start  ###############
######################################################################


def get_difficulty_params(difficulty: int) -> DifficultyParams:
    return DIFFICULTY_MAPPING.get(difficulty, DIFFICULTY_MAPPING[2])

# Heuristic to check if file looks like a resume
def is_likely_resume(text: str) -> bool:
    keywords = [
        "education", "experience", "skills", "projects", "certifications",
        "objective", "summary", "profile", "technologies", "work", "responsibilities"
    ]
    matches = sum(1 for kw in keywords if kw in text.lower())
    return matches >= 2    # at least 2 sections must match

# Unified resume extractor for PDF and DOCX
async def extract_text_from_resume(uploaded_file: UploadFile) -> str:
    filename = uploaded_file.filename.lower()
    try:
        if filename.endswith(".pdf"):
            reader = PyPDF2.PdfReader(uploaded_file.file)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text.strip() + "\n"
        elif filename.endswith(".docx"):
            doc = Document(uploaded_file.file)
            text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        else:
            raise HTTPException(status_code=400, detail="Only .pdf and .docx files are supported.")

        text = text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="The uploaded resume file is empty.")
        if not is_likely_resume(text):
            raise HTTPException(status_code=400, detail="Uploaded file does not appear to be a resume.")
        return text
    except Exception as e:
        logger.error(f"Resume processing error for {filename}: {e}")
        raise HTTPException(status_code=400, detail="Failed to process the uploaded file. Ensure it is not corrupted or scanned.")

# Bedrock Mistral Invocation
async def call_mistral(prompt: str, params: DifficultyParams) -> str:
    try:
        body = {
            "prompt": f"<s>[INST] {prompt} [/INST]",
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k
        }
        response = bedrock.invoke_model(
            modelId=BEDROCK_MODEL_ID,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json"
        )
        response_body = json.loads(response["body"].read())
        outputs = response_body.get("outputs", response_body)
        return outputs[0]["text"] if isinstance(outputs, list) else outputs.get("text", "")
    except Exception as e:
        logger.error(f"Mistral error: {e}")
        raise HTTPException(status_code=500, detail="Model error")

# Interview Question Generation
@router.post("/interview-questions", response_model=InterviewResponse)
async def generate_interview_questions(
    pdf_file: UploadFile = File(...),
    difficulty: int = Form(..., ge=1, le=3),
    job_description: Optional[str] = Form(None)
):
    resume_text = await extract_text_from_resume(pdf_file)
    
    prompt = f"""Generate interview questions based on this resume:
{resume_text}
"""
    if job_description:
        prompt += f"\nJob description:\n{job_description}"
    prompt += "\n\nReturn questions as a numbered list."

    params = get_difficulty_params(difficulty)
    response_text = await call_mistral(prompt, params)

    questions = [q.strip() for q in re.findall(r"\d+\.\s*(.+?)(?=\n\d+\.|\Z)", response_text)]
    if not questions:
        raise HTTPException(status_code=500, detail="No questions found")
    return InterviewResponse(generated_questions=questions)



######################################################################
############### Interview generation Endpoint  finish  ###############
######################################################################




######################################################################
###################### Evaluation Endpoint  Start###########################
######################################################################

class QAItem(BaseModel):
    question: str
    answer: str

class EvalRequest(BaseModel):
    items: List[QAItem]

@router.post("/evaluate")
async def evaluate_answers(request: EvalRequest):
    user_prompt = "Evaluate the following Q&A pairs:\n\n"
    for idx, item in enumerate(request.items, 1):
        user_prompt += f"{idx}.\nQ: {item.question.strip()}\nA: {item.answer.strip()}\n\n"

    system_prompt = (
        "You are an expert evaluator. For each Q&A, respond in the format:\n"
        "Question <n>:\n"
        "Clarity_num: <1-10>\n"
        "Relevance_num: <1-10>\n"
        "Communication: <1-10>\n"
        "confidence: <1-10>\n"
        "structure: <1-10>\n"
        "Suggestions: <...>\n"
        "Improvements: <where to improve....>\n"
        "Example_answer:<...>\n"

        "Give detailed, human feedback. Do not return JSON."
    )

    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    params = DifficultyParams(max_tokens=1000, temperature=0.3, top_p=0.9)

    raw_text = await call_mistral(full_prompt, params)

    results = []
    qa_blocks = re.split(r"Question\s+(\d+):", raw_text)
    for i in range(1, len(qa_blocks), 2):
        number = int(qa_blocks[i])
        text = qa_blocks[i+1]
        if number > len(request.items):
            continue

        def extract(pattern): return re.search(pattern, text, re.IGNORECASE)

        result = {
            "question": request.items[number - 1].question,
            "answer": request.items[number - 1].answer,
            "clarity_score": extract(r"clarity_num:\s*(\d+)").group(1),
            "relevance_score": extract(r"Relevance_num:\s*(\d+)").group(1),
            "suggestion": extract(r"Suggestions:\s*(.*?)(?:\n|$)").group(1),
            "communication": extract(r"communication:\s*(\d+)").group(1),
            "confidence": extract(r"confidence:\s*(\d+)").group(1),
            "structure": extract(r"structure:\s*(\d+)").group(1),
            "improvements": extract(r"Improvements:\s*(.*?)(?:\n|$)").group(1),
            "example_answer": extract(r"Example_answer:\s*(.*?)(?:\n|$)").group(1)
        }

        results.append(result)

    return {"results": results}









#############################################################################
###################### Evaluation Endpoint  Finish ###########################
#############################################################################




############################################################ Health Check Endpoint #####################################################

# Health check endpoint
@router.get("/health")
async def health_check():
    return JSONResponse(content={"status": "ok, server is healthy"}, status_code=200)


############################################################ Health Check Endpoint #####################################################



############################################################## Transcribe Endpoint Start  ######################################################
s3=boto3.client("s3",region_name="ap-south-1")
transcribe=boto3.client("transcribe",region_name="ap-south-1")

BUCKET_NAME = "smart-interview"  # Replace with your S3 bucket name
AUDIO_FOLDER = "recorded_files"  # Folder in S3 where audio files are stored


class TranscribeAndEvaluateRequest(BaseModel):
    student_id: str
    filenames: List[str]
    questions: List[str]

@router.post("/transcribe-and-evaluate")
async def transcribe_and_evaluate(request: TranscribeAndEvaluateRequest):
    if not request.filenames:
        raise HTTPException(status_code=400, detail="No filenames provided")
    if not request.student_id:
        raise HTTPException(status_code=400, detail="No student ID provided")
    # 1. Transcription part (reuse your existing logic)
    transcripts = []
    for filename in request.filenames:
        job_id = str(uuid.uuid4())
        job_name = f"job-{job_id}"
        s3_uri = f"s3://{BUCKET_NAME}/{AUDIO_FOLDER}/{request.student_id}/{filename}"
        output_key = f"transcriptions/{request.student_id}/{filename}.json"

        try:
            transcribe.start_transcription_job(
                TranscriptionJobName=job_name,
                Media={"MediaFileUri": s3_uri},
                MediaFormat=filename.split(".")[-1],
                LanguageCode="en-US",
                OutputBucketName=BUCKET_NAME,
                OutputKey=output_key
            )
            while True:
                status_response = transcribe.get_transcription_job(TranscriptionJobName=job_name)
                status = status_response['TranscriptionJob']['TranscriptionJobStatus']
                if status in ['COMPLETED', 'FAILED']:
                    break
                time.sleep(2)

            if status == 'COMPLETED':
                s3_response = s3.get_object(
                    Bucket=BUCKET_NAME,
                    Key=output_key
                )
                transcript_json = json.loads(s3_response['Body'].read())
                transcript_text = transcript_json['results']['transcripts'][0]['transcript']
                transcripts.append({"filename": filename, "text": transcript_text})
            else:
                transcripts.append({"filename": filename, "error": "Transcription failed"})

        except Exception as e:
            transcripts.append({"filename": filename, "error": str(e)})

    # 2. Prepare Q&A pairs for evaluation
    # Use min length of transcripts and questions to pair them
    valid_transcripts = [t for t in transcripts if "text" in t]
    min_len = min(len(valid_transcripts), len(request.questions))
    
    qa_items = []
    for i in range(min_len):
        qa_items.append(QAItem(
            question=request.questions[i],
            answer=valid_transcripts[i]["text"]
        ))

    # 3. Call your evaluation function (directly, since it's async)
    # Reuse your evaluate_answers logic by calling it internally
    eval_request = EvalRequest(items=qa_items)
    evaluation_result = await evaluate_answers(eval_request)

    # 4. Return evaluation + transcripts for transparency
    return {
        "transcripts": transcripts,
        "evaluation": evaluation_result
    }

            

# Add the router to the FastAPI app
app.include_router(router)

# Development server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
