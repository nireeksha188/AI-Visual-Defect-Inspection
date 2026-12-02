from fastapi import FastAPI

app = FastAPI(
    title="AI Visual Defect Inspection System",
    description="AI-powered industrial quality inspection API",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "AI Visual Defect Inspection System is running!"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }