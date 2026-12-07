# 담당자: 최윤하 | 날짜: 2026-12-07 | 기능: 금융 AI와 정보계 리포트 경로를 등록하고 개발 프론트 출처와 응답 캐시 정책을 설정한다.
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from analytics.api.bank_reports import internal_router, router as bank_router
from analytics.api.financial_chat import router as financial_chat_router
from analytics.api.reports import router

load_dotenv()
app = FastAPI(title="우리두리정산 AI Analytics")
app.include_router(router)
app.include_router(financial_chat_router)
app.include_router(bank_router)
app.include_router(internal_router)


# 담당자: 최윤하 | 날짜: 2026-12-06 | 기능: 은행 세션으로 조회한 결과를 브라우저나 공유 캐시에 저장하지 않도록 한다.
@app.middleware("http")
async def report_cache_policy(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/bank-reports/"):
        response.headers["Cache-Control"] = "private, no-store"
    return response


if frontend_origin := os.getenv("ANALYTICS_FRONTEND_ORIGIN"):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[frontend_origin],
        allow_credentials=True,
        allow_methods=["GET"],
    )


@app.get("/health")
def health_check():
    return {"status": "ok"}
