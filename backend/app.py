from fastapi import FastAPI
from pydantic import BaseModel
from .query import generate_answer
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
@app.get("/")
def health():
    return {"status": "RAG backend running"}
origins = ["*"]  # allow frontend access 
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Question(BaseModel):
    query: str

@app.post("/ask")
def ask_question(payload: Question):
    return generate_answer(payload.query)
