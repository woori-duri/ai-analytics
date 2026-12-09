#!/usr/bin/env bash
# 담당자: 김다윤
# 날짜: 2026-12-07
# 기능: 검증한 main 커밋을 Python EC2에 배포하고 기동 실패 시 이전 컨테이너를 복구합니다.
set -euo pipefail
revision=${1:?Commit SHA required}
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || exit 2
for dependency in docker curl git runuser flock python3 systemctl install; do
    command -v "$dependency" >/dev/null
done
cd /home/ssm-user/apps/ai-analytics
exec 9>/var/lock/wooriduri-ai-deploy.lock
flock -n 9 || { echo 'Another Python deployment is running'; exit 1; }
test -f .env
test -f /home/ssm-user/.ssh/wooriduri-ai-deploy
test -z "$(runuser -u ssm-user -- git status --porcelain)"
test "$(runuser -u ssm-user -- git branch --show-current)" = main
git_ssh='ssh -i /home/ssm-user/.ssh/wooriduri-ai-deploy -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes'
runuser -u ssm-user -- env GIT_SSH_COMMAND="$git_ssh" git fetch origin main
# Refuse obsolete pipelines if main changed during Jenkins validation.
test "$(runuser -u ssm-user -- git rev-parse origin/main)" = "$revision"
runuser -u ssm-user -- git merge --ff-only "$revision"
test "$(runuser -u ssm-user -- git rev-parse HEAD)" = "$revision"
image="wooriduri-ai:$revision"
docker build -t "$image" .
# Validate the real Python 3.12 runtime without production credentials or network.
docker run --rm --network none --env ETL_MYSQL_INTEGRATION=0 \
    --env PYTHONPATH=/app \
    --mount "type=bind,src=$PWD/tests,dst=/tests,readonly" \
    --mount "type=bind,src=$PWD/scripts,dst=/app/scripts,readonly" \
    --mount "type=bind,src=$PWD/training-data/llm,dst=/app/training-data/llm,readonly" \
    --entrypoint python "$image" -m unittest discover -s /tests -v
docker container inspect wooriduri-ai >/dev/null
if docker container inspect wooriduri-ai-rollback >/dev/null 2>&1; then
    echo 'Rollback container exists; inspect it before retrying'
    exit 1
fi
renamed=false
rollback() {
    trap - ERR INT TERM
    if [ "$renamed" = true ]; then
        docker rm -f wooriduri-ai >/dev/null 2>&1 || true
        docker rename wooriduri-ai-rollback wooriduri-ai
    fi
    docker start wooriduri-ai >/dev/null
    echo 'Deployment failed; previous container restored'
    exit 1
}
trap rollback ERR INT TERM
docker stop wooriduri-ai >/dev/null
docker rename wooriduri-ai wooriduri-ai-rollback
renamed=true
docker run -d --name wooriduri-ai --restart unless-stopped \
    --env-file .env --network host \
    --log-opt max-size=10m --log-opt max-file=3 "$image" >/dev/null
ready=false
for attempt in {1..60}; do
    if curl --fail --silent --max-time 3 http://127.0.0.1:8000/health \
        | python3 -c 'import json,sys; sys.exit(json.load(sys.stdin).get("status") != "ok")' \
        && [ "$(docker inspect -f '{{.State.Running}}' wooriduri-ai)" = true ]; then
        ready=true
        break
    fi
    sleep 3
done
test "$ready" = true
trap - ERR INT TERM
docker rm wooriduri-ai-rollback >/dev/null
install -m 0644 ci/systemd/wooriduri-analytics-etl.{service,timer} /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now wooriduri-analytics-etl.timer
echo "Python deployment succeeded: $revision"
