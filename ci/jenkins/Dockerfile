# 담당자: 김다윤
# 날짜: 2026-12-07
# 기능: 기존 공용 Jenkins 이미지에 Python과 로컬 MySQL 통합 테스트 의존성을 추가합니다.
# 기존 프론트 Jenkins Dockerfile로 만든 로컬 이미지를 재사용합니다.
FROM wooriduri-jenkins:frontend
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv \
    && python3 -m venv /opt/jenkins-python \
    && /opt/jenkins-python/bin/pip install --no-cache-dir 'PyMySQL[rsa]==1.1.2' 'python-dotenv==1.2.1' \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/opt/jenkins-python/bin:${PATH}"
USER jenkins
