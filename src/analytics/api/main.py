
from fastapi import FastAPI

app = FastAPI(title="우리두리정산 AI Analytics")


@app.get("/health")
def health_check():
    return {"status": "ok"}
