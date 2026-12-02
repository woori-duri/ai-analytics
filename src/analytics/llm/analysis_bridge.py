# 담당자: AI analytics | 날짜: 2026-12-02 | 기능: 검증된 LLM 도구를 기존 분석 API와 저장 결과에 연결합니다.
"""Validated read-only analytics API dispatcher and frontend response adapter."""
from __future__ import annotations

import json
import math
import os
from urllib.parse import quote, urlparse
import requests
from analytics.llm.contracts import TOOLS

PATHS = {name: path for name, path in TOOLS.items() if path}
PATHS['public_fusion_report'] = '/api/v1/analytics/public-fusion'
PATHS['dynamic_statistics'] = '/api/v1/analytics/breakdown'

class AnalysisFailure(RuntimeError):
    def __init__(self, status: str, message: str, execution_status: str):
        super().__init__(message)
        self.status = status
        self.execution_status = execution_status

def analytics_base_url() -> str:
    value = os.getenv('AI_ANALYTICS_API_BASE_URL', '').rstrip('/')
    parsed = urlparse(value)
    if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost'} or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
        raise AnalysisFailure('execution_failed', '분석 API 연결이 설정되지 않았습니다.', 'unavailable')
    return value


def available_period() -> str | None:
    try:
        response = requests.get(analytics_base_url() + '/api/v1/analytics/coverage',
                                timeout=3, allow_redirects=False)
        data = response.json() if response.status_code == 200 else {}
        if data.get('start_date') and data.get('end_date'):
            return f"조회 가능한 결제 데이터 기간: {data['start_date']} ~ {data['end_date']}"
    except (requests.RequestException, ValueError, AnalysisFailure):
        pass
    return None

def fetch_analysis(tool: str, arguments: dict, session=None) -> dict:
    if tool not in PATHS:
        raise AnalysisFailure('unsupported', '실제 조회 API가 없는 분석 도구입니다.', 'unsupported')
    path = PATHS[tool]
    params = dict(arguments)
    if tool == 'dynamic_statistics':
        filters = params['filters']
        if (set(filters) - {'industry', 'platform_id', 'merchant_id'}
                or params['comparison'] is not None or 'cancel_amount' in params['metrics']):
            raise AnalysisFailure('unsupported', '요청한 필터 또는 비교 방식은 실제 분석 API에서 지원하지 않습니다.', 'unsupported')
        params = {**params['period'], 'group_by':params['group_by'], **filters}
    if tool == 'anomaly_detail':
        path = path.replace('{anomaly_id}', quote(params.pop('anomaly_id'), safe=''))
    client = session or requests
    try:
        response = client.get(analytics_base_url() + path, params=params,
                              timeout=float(os.getenv('AI_ANALYTICS_TIMEOUT_SECONDS', '15')),
                              allow_redirects=False)
    except requests.RequestException as exc:
        raise AnalysisFailure('execution_failed', '분석 API 연결에 실패했습니다.', 'failed') from exc
    if response.status_code in (401, 403):
        raise AnalysisFailure('forbidden', '분석 데이터 접근 권한이 없습니다.', 'forbidden')
    if response.status_code == 422:
        raise AnalysisFailure('insufficient_data', '요청 조건에 맞는 저장 모델 또는 데이터가 없습니다.', 'insufficient_data')
    if response.status_code == 404:
        raise AnalysisFailure('insufficient_data', '해당 분석 결과를 찾을 수 없습니다.', 'no_data')
    if response.status_code != 200:
        raise AnalysisFailure('execution_failed', f'분석 API가 HTTP {response.status_code}을 반환했습니다.', 'failed')
    try:
        payload = response.json()
    except ValueError as exc:
        raise AnalysisFailure('execution_failed', '분석 API 응답이 JSON이 아닙니다.', 'failed') from exc
    if not isinstance(payload, dict):
        raise AnalysisFailure('execution_failed', '분석 API 응답 형식이 올바르지 않습니다.', 'failed')
    if tool == 'settlements' and payload.get('items') == []:
        try:
            summary = client.get(analytics_base_url() + PATHS['summary'],
                                 params={k:v for k,v in arguments.items() if k in {'start_date','end_date','platform_id','merchant_id'}},
                                 timeout=float(os.getenv('AI_ANALYTICS_TIMEOUT_SECONDS', '15')),
                                 allow_redirects=False)
            if summary.status_code == 200:
                detail = summary.json()
                if isinstance(detail, dict) and isinstance(detail.get('settlements'), dict):
                    return {'settlements':detail['settlements'], 'data_as_of':detail.get('data_as_of')}
        except (requests.RequestException, ValueError):
            pass
    return payload

def number(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise AnalysisFailure('execution_failed', '분석 수치 형식이 올바르지 않습니다.', 'failed')
    return value

def render_analysis(tool: str, payload: dict) -> dict:
    warnings = []
    if payload.get('data_as_of'):
        warnings.append(f"데이터 적재 기준: {payload['data_as_of']}")
    if payload.get('training_start_date') and payload.get('training_end_date'):
        warnings.append(f"모델 학습 기간: {payload['training_start_date']} ~ {payload['training_end_date']}")
    if tool == 'summary':
        sales, settlements = payload.get('sales'), payload.get('settlements')
        if not isinstance(sales, dict) or not isinstance(settlements, dict):
            raise AnalysisFailure('execution_failed', '요약 응답 구조가 올바르지 않습니다.', 'failed')
        if not sales.get('transaction_count') and not settlements.get('settlement_count'):
            raise AnalysisFailure('insufficient_data', '요청 기간에 결과가 없습니다. 조회 가능한 데이터 기간을 확인해 주세요.', 'no_data')
        specs = [('gross_sales','총 결제액','KRW',sales), ('net_sales','순결제액','KRW',sales),
                 ('transaction_count','거래 건수','count',sales), ('average_payment_amount','평균 결제액','KRW',sales),
                 ('scheduled_amount','정산 예정액','KRW',settlements), ('paid_amount','지급액','KRW',settlements),
                 ('held_amount','보류액','KRW',settlements)]
        kpis = [{'label': label, 'value': number(source.get(key)), 'unit': unit}
                for key,label,unit,source in specs]
        return {'answer':'조회 기간의 결제 및 정산 요약입니다.', 'insights':[], 'kpis':kpis,
                'visualizations':[], 'tables':[], 'warnings':warnings}
    if tool == 'settlements' and isinstance(payload.get('settlements'), dict):
        values = payload['settlements']
        return {'answer':'조회 기간의 정산 요약입니다. 보류액이 없으면 값이 제공되지 않습니다.',
                'insights':[], 'kpis':[{'label':label,'value':number(values.get(key)),'unit':'KRW'}
                                       for key,label in [('scheduled_amount','정산 예정액'),('held_amount','보류액'),('paid_amount','지급액')]],
                'visualizations':[], 'tables':[], 'warnings':warnings}
    if tool == 'anomaly_detail':
        row = {key: value for key,value in payload.items() if key not in {'model_version','data_as_of'}}
        return {'answer':f"이상징후 {row.get('anomaly_id','')}의 저장된 탐지 근거입니다.",
                'insights':[str(row['reason'])] if row.get('reason') else [], 'kpis':[],
                'visualizations':[], 'tables':[table([row], '이상징후 상세')], 'warnings':warnings}
    items = payload.get('items')
    if not isinstance(items, list):
        raise AnalysisFailure('execution_failed', '분석 목록 응답 구조가 올바르지 않습니다.', 'failed')
    if not items:
        raise AnalysisFailure('insufficient_data', '요청 기간에 분석 결과가 없습니다. 조회 가능한 데이터 기간을 확인해 주세요.', 'no_data')
    if len(items) > 500:
        warnings.append('처음 500개 항목만 표시합니다.')
        items = items[:500]
    if tool in {'breakdown', 'dynamic_statistics'}:
        rows = []
        for item in items:
            dimensions = item.get('dimension_values', [])
            row = {entry['dimension']:entry.get('value') for entry in dimensions if isinstance(entry,dict) and entry.get('dimension')}
            rows.append({**row, **{k:v for k,v in item.items() if k != 'dimension_values'}})
        items = rows
    if tool in {'merchant_clusters','payment_clusters'}:
        rows = []
        for item in items:
            rows.append({k:(json.dumps(v, ensure_ascii=False) if isinstance(v,(dict,list)) else v)
                         for k,v in item.items() if isinstance(v,(str,int,float,bool,dict,list)) or v is None})
        insights = [str(item['insight']) for item in items if item.get('insight')]
        tables = [table(rows,'군집별 규모 및 특성')]
        if tool == 'payment_clusters' and payload.get('industry_distribution'):
            tables.append(table(payload['industry_distribution'][:500], '업종별 군집 분포'))
        return {'answer':f'저장된 {len(items)}개 군집 결과입니다.', 'insights':insights,
                'kpis':[], 'visualizations':[], 'tables':tables, 'warnings':warnings}
    if tool == 'anomalies':
        return {'answer':f'저장된 이상징후 {len(items)}건입니다.', 'insights':[], 'kpis':[],
                'visualizations':[], 'tables':[table(items,'이상징후 탐지 결과')], 'warnings':warnings}
    xkeys = {'payments':'period','settlements':'period','deposits':'pg_id',
             'payment_methods':'payment_method','industries':'industry','platforms':'platform_id',
             'merchants':'merchant_id','forecast':'date','public_fusion_report':'date'}
    xkey = xkeys.get(tool)
    if tool in {'breakdown', 'dynamic_statistics'}:
        xkey = next((key for key in items[0] if key not in {'gross_sales','transaction_count','share_rate','average_payment_amount'}),None)
    if not xkey:
        raise AnalysisFailure('execution_failed', '차트 기준 필드가 없습니다.', 'failed')
    metrics = [key for key in ('gross_sales','transaction_count','net_sales','average_payment_amount',
               'scheduled_amount','paid_amount','held_amount','deposit_amount','reserved_amount',
               'returned_amount','unsettled_amount','available_amount','share_rate','predicted_value')
               if any(key in item for item in items)]
    rows = []
    for item in items:
        row = {k:v for k,v in item.items() if isinstance(v,(str,int,float,bool)) or v is None}
        if xkey not in row:
            raise AnalysisFailure('execution_failed', '분석 기준 값이 없습니다.', 'failed')
        for key in metrics:
            row[key] = number(row.get(key))
        rows.append(row)
    charts = [{'id':f'{tool}-{key}', 'type':'line' if tool in {'payments','settlements','forecast'} else 'bar',
               'title':key, 'x_key':xkey, 'series':[{'key':key,'label':key,'unit':'count' if key == 'predicted_value' and payload.get('metric') == 'TRANSACTION_COUNT' else unit(key)}],
               'data':[{xkey:str(row[xkey]),key:row[key]} for row in rows]} for key in metrics]
    if tool in {'forecast', 'public_fusion_report'}:
        warnings.append('예측값이며 실제 결제 결과가 아닙니다.')
    result_table = table(rows,'분석 결과')
    if payload.get('metric') == 'TRANSACTION_COUNT':
        for column in result_table['columns']:
            if column['key'] == 'predicted_value':
                column['unit'] = 'count'
    tables = [result_table]
    insights = []
    evaluation = payload.get('evaluation')
    if tool == 'forecast' and isinstance(evaluation, dict):
        if evaluation.get('selected_model'):
            insights.append(f"선택된 예측 모델: {evaluation['selected_model']}")
        if isinstance(evaluation.get('models'), list) and evaluation['models']:
            tables.append(table(evaluation['models'], '저장된 모델 평가'))
    if tool == 'public_fusion_report' and isinstance(evaluation, dict):
        insights.append(f"공공데이터 융합 실험: {evaluation.get('variant')}, 선택 모델: {evaluation.get('model')}")
        scores = {'구간':'검증', **evaluation.get('validation', {})}
        test_scores = {'구간':'시험', **evaluation.get('test', {})}
        tables.append(table([scores, test_scores], '공공데이터 융합 모델 평가'))
    return {'answer':f'{len(rows)}개 실제 분석 항목을 조회했습니다.', 'insights':insights, 'kpis':[],
            'visualizations':charts, 'tables':tables, 'warnings':warnings}

def unit(key):
    if key in {'transaction_count'}:
        return 'count'
    if key == 'share_rate':
        return 'percent'
    return 'KRW'

def table(rows, title):
    keys = list(dict.fromkeys(k for row in rows for k in row))[:15]
    return {'title':title, 'columns':[{'key':k,'label':k,'unit':unit(k) if k in {'gross_sales','transaction_count','predicted_value','share_rate'} else ''} for k in keys],
            'rows':[{k:v for k,v in row.items() if k in keys} for row in rows]}
