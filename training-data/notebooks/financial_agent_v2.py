# Step 34. LangGraph 기반 분석 계획 검증, 재시도 및 기존 Tool 호출
# 학습 모델은 외부 GPU 서버에서 실행. 이 모듈은 CPU 환경에서 사용.
import json
import os
import re
import logging
from copy import deepcopy
from datetime import date, timedelta
from typing import TypedDict, Any
from urllib.request import Request, urlopen
from langgraph.graph import StateGraph, START, END

TOOL_LABELS = {'get_statistics':'기본 통계','compare_periods':'기간 비교','get_transaction_trend':'거래 추이','forecast_transactions':'미래 예측','detect_anomalies':'이상징후','analyze_merchant_clusters':'입점사 군집','analyze_payment_clusters':'결제 패턴 군집','find_association_rules':'연관규칙','dynamic_analysis':'맞춤형 분석'}
KPI_LABELS = {'gross_sales':'원승인 결제금액','transaction_count':'거래건수','cancel_sales':'취소액','cancel_count':'취소건수','net_sales':'순매출','avg_payment_amount':'평균 결제금액','active_platforms':'활성 플랫폼 수','active_merchants':'활성 입점사 수'}


# 최근 N일: 데이터 기준일 포함. 명시 날짜나 복수 기간은 덮어쓰지 않는다.
def normalize_recent_dates(raw, question, data_as_of):
    plan = json.loads(raw) if isinstance(raw, str) else deepcopy(raw)
    if plan.get('action') != 'analyze':
        return plan
    periods = re.findall(r'(?:최근|지난)\s*(\d{1,3})\s*일(?!\d)', question)
    ambiguous = re.search(r'\d{4}[-./]\d|\d+\s*월\s*\d+\s*일|\d+\s*일\s*(?:전|부터|까지)|(?:지난|이번|다음)\s*(?:달|주|월|분기)|(?:최근|지난)\s*\d+\s*(?:개월|주|년)|(?:전년|전월|전주|직전|이전)', question)
    if len(periods) != 1 or ambiguous:
        return plan
    n = int(periods[0])
    if not 1 <= n <= 366:
        return plan
    end = date.fromisoformat(data_as_of)
    start = end - timedelta(days=n-1)
    for call in plan.get('tool_calls', []):
        if call.get('tool_name') == 'forecast_transactions':
            continue
        args = call.get('arguments', {})
        f = args.get('filters', args)
        if 'start_date' in f and 'end_date' in f:
            f.update(start_date=start.isoformat(), end_date=end.isoformat())
    return plan


def build_entity_guard(frame):
    # 식별자 유효성 검증이며 권한 검증을 대체하지 않는다.
    platforms = set(frame['platform_id'].dropna().astype(str))
    merchants = set(frame['merchant_id'].dropna().astype(str))
    industries = set(frame['industry'].dropna().astype(str))
    pairs = set(map(tuple, frame[['platform_id', 'merchant_id']].dropna().astype(str).drop_duplicates().itertuples(index=False, name=None)))

    def mentions(question, values):
        # 숫자만 있는 ID는 명시적으로 코드가 제시된 경우만 인정.
        return {v for v in values if v and (not v.isdigit() or re.search(r'(?:코드|ID|id)\s*[:=]?\s*'+re.escape(v)+r'(?![0-9])', question)) and re.search(r'(?<![A-Za-z0-9_-])'+re.escape(v)+r'(?![A-Za-z0-9_-])', question)}

    def preflight(question):
        m = mentions(question, merchants) | set(re.findall(r'(?<![A-Za-z0-9_-])EX-M\d+(?![A-Za-z0-9_-])', question))
        p = mentions(question, platforms) | set(re.findall(r'(?<![A-Za-z0-9_-])EX-P\d+(?![A-Za-z0-9_-])', question))
        if m and not p:
            return {'action':'clarify','tool_calls':[], 'visualizations':[], 'message':'입점사가 소속된 플랫폼 코드를 알려주세요.'}
        return None

    def check(question, tool_name, args):
        f = args.get('filters', args)
        p, m, i = (f.get(k) for k in ('platform_id','merchant_id','industry'))
        if p is not None and str(p) not in platforms:
            raise ValueError('등록되지 않은 플랫폼 코드')
        if m is not None and (str(p), str(m)) not in pairs:
            raise ValueError('등록되지 않은 플랫폼/입점사 조합')
        if i is not None and str(i) not in industries:
            raise ValueError('등록되지 않은 업종 코드')
        p_requested = mentions(question, platforms)
        m_requested = mentions(question, merchants)
        if len(p_requested) == 1 and str(p) not in p_requested:
            raise ValueError('질문에 지정된 플랫폼 필터 누락 또는 불일치')
        if len(m_requested) == 1 and str(m) not in m_requested:
            raise ValueError('질문에 지정된 입점사 필터 누락 또는 불일치')
        if len(p_requested) > 1 or len(m_requested) > 1:
            raise ValueError('복수 코드 비교는 별도 계획이 필요합니다.')

    return preflight, check

class RemotePlanner:
    def __init__(self, url, key, timeout=90):
        self.url, self.key, self.timeout = url.rstrip('/'), key, timeout
    def __call__(self, question, data_as_of, industry_map, feedback=''):
        body = json.dumps(dict(question=question, data_as_of=data_as_of, industry_map=industry_map, feedback=feedback), ensure_ascii=False).encode()
        request = Request(self.url+'/plan', data=body, headers={'Content-Type':'application/json', 'Authorization':'Bearer '+self.key}, method='POST')
        with urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        return result['raw']

class State(TypedDict, total=False):
    question: str
    data_as_of: str
    industry_map: dict
    attempts: int
    feedback: str
    raw: str
    plan: dict
    results: list
    error: str
    response: dict


def build_agent(planner, registry, parse_plan, validate_call, safe_json, check_scope=None, entity_guard=None):
    # registry는 서버가 관리하는 허용 Tool만 주입. 사용자 입력으로 교체하지 않음.
    def plan_node(state):
        try:
            if entity_guard:
                clarification = entity_guard[0](state['question'])
                if clarification:
                    return {'raw':json.dumps(clarification, ensure_ascii=False), 'attempts':state.get('attempts',0)+1, 'error':''}
            raw = planner(state['question'], state['data_as_of'], state.get('industry_map', {}), state.get('feedback',''))
            return {'raw':raw, 'attempts':state.get('attempts',0)+1, 'error':''}
        except Exception:
            return {'error':'LLM 추론 서버에 연결할 수 없거나 응답이 지연되었습니다.', 'attempts':state.get('attempts',0)+1}

    def validate_node(state):
        try:
            plan = parse_plan(normalize_recent_dates(state['raw'], state['question'], state['data_as_of']))
            calls = []
            if plan.action == 'analyze' and plan.message is not None:
                raise ValueError('analyze requires null message')
            for call in plan.tool_calls:
                args = validate_call(call)
                if call.tool_name not in registry:
                    raise ValueError('unknown tool')
                filters = args.get('filters', args)
                for field in ('start_date','end_date','origin_date'):
                    if filters.get(field) and date.fromisoformat(filters[field]) > date.fromisoformat(state['data_as_of']):
                        raise ValueError('분석 관측 기간은 마지막 관측일 이후일 수 없습니다.')
                if call.tool_name == 'dynamic_analysis':
                    groups, metrics = args['group_by'], args['metrics']
                    if len(groups)>3 or not 1<=len(metrics)<=6 or len(set(groups))!=len(groups) or len(set(metrics))!=len(metrics):
                        raise ValueError('동적 분석 group_by/metrics 조건 오류')
                    if args.get('sort_by') and args['sort_by'] not in metrics:
                        raise ValueError('sort_by must be a selected metric')
                    if not 1<=args.get('limit',50)<=100:
                        raise ValueError('limit must be between 1 and 100')
                if entity_guard:
                    entity_guard[1](state['question'], call.tool_name, args)
                if check_scope:
                    check_scope(call.tool_name,args)
                calls.append({'tool_name':call.tool_name,'arguments':args})
            data = plan.model_dump(mode='json'); data['tool_calls']=calls
            return {'plan':data,'feedback':''}
        except Exception:
            # 구체적인 원본 오류/데이터는 외부 응답에 노출하지 않음.
            return {'plan':{},'feedback':'등록된 Tool과 파라미터, 날짜 범위, 코드, 출력 JSON 규칙을 확인하세요.'}

    def execute_node(state):
        results=[]
        for call in state['plan']['tool_calls']:
            name,args=call['tool_name'],call['arguments']
            try:
                result=safe_json(registry[name].invoke(args))
                if not isinstance(result,dict):
                    raise ValueError('unexpected tool output')
                results.append({'tool':name,'arguments':args,'status':result.get('status','success'),'result':result})
            except Exception:
                logging.getLogger(__name__).exception('Financial tool execution failed: %s', name)
                results.append({'tool':name,'arguments':args,'status':'error','result':{}})
        return {'results':results}

    def response_node(state):
        plan=state.get('plan') or {}
        results=state.get('results',[])
        out={'status':'error','summary':'','kpis':[],'charts':[],'tables':[],'insights':[],'datasets':[], 'metadata':{'data_as_of':state['data_as_of'],'attempts':state.get('attempts',0),'tool_statuses':[]}}
        if state.get('error'):
            out['summary']=state['error']
        elif not plan:
            out['summary']='분석 계획을 확인하지 못했습니다. 기간과 분석 대상을 구체적으로 입력해 주세요.'
        elif plan['action'] != 'analyze':
            out.update(status=plan['action'],summary=plan['message'])
        else:
            good=0; empty=0; errors=0
            for i,item in enumerate(results):
                name=item['tool']; label=TOOL_LABELS.get(name,name); result=item['result']; data=result.get('data')
                status=item['status']
                out['metadata']['tool_statuses'].append({'tool':name,'arguments':item['arguments'],'status':status})
                if status not in ('success','ready','ok','READY','SUCCESS','OK'):
                    if status in ('no_data','NO_DATA'): empty+=1; out['insights'].append(label+': 조회 가능한 데이터가 없습니다.')
                    else: errors+=1; out['insights'].append(label+': 분석을 완료하지 못했습니다.')
                    continue
                if data == [] and name != 'find_association_rules':
                    empty+=1; out['insights'].append(label+': 조회 가능한 결과가 없습니다.'); continue
                good+=1
                did=f'dataset_{i+1}'
                out['datasets'].append({'id':did,'tool':name,'data':result})
                if name=='get_statistics' and isinstance(data,dict):
                    for k,v in data.items():
                        if k in KPI_LABELS and isinstance(v,(int,float)) and not isinstance(v,bool):
                            out['kpis'].append({'label':KPI_LABELS[k],'value':v,'unit':'원' if k.endswith('sales') or k=='avg_payment_amount' else '건' if k.endswith('count') else '개','dataset_id':did,'field':k})
                    if isinstance(data.get('gross_sales'),(int,float)) and isinstance(data.get('transaction_count'),(int,float)):
                        out['insights'].append(f"원승인 결제금액 {data['gross_sales']:,.0f}원, 거래 {data['transaction_count']:,.0f}건입니다.")
                if isinstance(data,list) and data and isinstance(data[0],dict):
                    out['tables'].append({'title':label,'dataset_id':did,'columns':list(data[0]),'rows':data[:100],'truncated':bool(result.get('truncated')) or len(data)>100})
                    # 실제 행에서 확인한 컬럼만 사용. 서로 다른 단위는 별도 차트.
                    if name=='get_transaction_trend' and 'period_date' in data[0]:
                        for field in ('gross_sales','transaction_count'):
                            if field in data[0]:
                                out['charts'].append({'type':'line','title':KPI_LABELS[field]+' 추이','dataset_id':did,'x_key':'period_date','y_key':field})
                    elif name=='dynamic_analysis' and len(result.get('group_by',[]))==1:
                        x=result['group_by'][0]
                        for field in result.get('metrics',[])[:3]:
                            if x in data[0] and field in data[0]:
                                out['charts'].append({'type':'bar','title':field,'dataset_id':did,'x_key':x,'y_key':field})
                if name=='detect_anomalies' and isinstance(data,dict):
                    for family, detail in data.items():
                        if not isinstance(detail,dict): continue
                        values=detail.get('data',[])
                        if isinstance(values,list) and values and isinstance(values[0],dict):
                            out['tables'].append({'title':label+' · '+str(family),'dataset_id':did,'columns':list(values[0]),'rows':values[:100],'truncated':bool(detail.get('truncated')) or len(values)>100})
                if name=='find_association_rules' and data==[]:
                    out['insights'].append('현재 설정의 연관규칙 조건을 충족한 결과가 없습니다.')
                if name=='forecast_transactions':
                    out['insights'].append('미래 예측은 추정값이며 확정 매출이 아닙니다.')
                if name=='detect_anomalies':
                    out['insights'].append('이상징후는 금융사고 확정 판정이 아닙니다.')
            out['status']='partial' if good and (errors or empty) else 'success' if good else 'error' if errors else 'no_data'
            out['summary']=f'분석 요청 {len(results)}개 중 {good}개를 완료했습니다.'
            if out['insights']:
                out['summary']+=' '+out['insights'][0]
        return {'response':out}

    graph=StateGraph(State)
    for name, fn in [('make_plan',plan_node),('validate_plan',validate_node),('execute_tools',execute_node),('respond',response_node)]: graph.add_node(name,fn)
    graph.add_edge(START,'make_plan')
    graph.add_conditional_edges('make_plan',lambda s:'respond' if s.get('error') else 'validate',{'respond':'respond','validate':'validate_plan'})
    graph.add_conditional_edges('validate_plan',lambda s: ('plan' if s['attempts']<2 else 'respond') if not s.get('plan') else ('execute' if s['plan']['action']=='analyze' else 'respond'),{'plan':'make_plan','respond':'respond','execute':'execute_tools'})
    graph.add_edge('execute_tools','respond'); graph.add_edge('respond',END)
    return graph.compile()
