/**
 * 담당자: 김다윤
 * 날짜: 2026-12-07
 * 기능: GitHub의 main 변경을 감지해 Python 단위·MySQL 통합 테스트 후 분석 EC2에 자동 배포합니다.
 */
pipeline {
    agent any
    // Job SCM의 Branch Specifier는 */main, GitHub Webhook은 /github-webhook/으로 설정합니다.
    triggers { githubPush() }
    options {
        skipDefaultCheckout(true)
        disableConcurrentBuilds()
        timeout(time: 60, unit: 'MINUTES')
    }
    parameters {
        booleanParam(name: 'DEPLOY_AI', defaultValue: true,
            description: '기본값은 검증 성공 후 Python 자동 배포입니다. 수동 검증만 할 때 해제하세요. 컨테이너 교체 중 잠시 중단됩니다.')
    }
    environment {
        AWS_PROFILE = 'wooriduri'
        AWS_DEFAULT_REGION = 'ap-northeast-2'
        AWS_PAGER = ''
        PYTHONPATH = 'src'
        PYTHONDONTWRITEBYTECODE = '1'
        // 단위 테스트와 EC2 이미지 검증에서는 DB 접근을 비활성화합니다.
        ETL_MYSQL_INTEGRATION = '0'
    }
    stages {
        stage('코드 가져오기') {
            // Pipeline script from SCM: Branch Specifier */main, Script Path Jenkinsfile.
            steps { checkout scm }
        }
        stage('Python 문법 검사') {
            steps {
                sh '''
                    set -eu
                    command -v python3 >/dev/null || {
                        echo 'Jenkins에 Python이 없습니다. ci/jenkins/Dockerfile로 실행 이미지를 준비하세요.'
                        exit 1
                    }
                    python3 --version
                    python3 -c 'import ast,pathlib; files=list(pathlib.Path("src").rglob("*.py"))+list(pathlib.Path("tests").rglob("*.py"))+list(pathlib.Path("scripts").rglob("*.py")); assert files; [ast.parse(p.read_text(encoding="utf-8"),filename=str(p)) for p in files]; print("Python syntax OK:",len(files),"files")'
                    bash -n scripts/deploy-ec2.sh
                '''
            }
        }
        stage('Python 단위 테스트') {
            steps {
                // 현재 unittest ETL 테스트는 표준 라이브러리만 필요합니다.
                sh 'python3 -m unittest discover -s tests -p test_etl.py -v'
            }
        }
        stage('로컬 은행 DB 통합 테스트') {
            steps {
                // 백엔드와 같은 로컬 테스트 DB용 Secret file을 읽습니다. RDS용 파일은 사용하지 않습니다.
                withCredentials([
                    file(credentialsId: 'wooriduri-local-db-env', variable: 'DB_ENV_FILE')
                ]) {
                    sh '''
                        set +x
                        set -eu
                        python3 scripts/test-local-db.py
                    '''
                }
            }
        }
        stage('Python EC2 배포') {
            when { expression { params.DEPLOY_AI } }
            steps {
                script {
                    def revision = sh(script: 'git rev-parse HEAD', returnStdout: true).trim()
                    def mainRevision
                    withCredentials([gitUsernamePassword(
                        credentialsId: scm.userRemoteConfigs[0].credentialsId,
                        gitToolName: 'Default'
                    )]) {
                        mainRevision = sh(script: 'git ls-remote origin refs/heads/main', returnStdout: true).trim().tokenize()[0]
                    }
                    if (revision != mainRevision) {
                        error('최신 main 커밋이 아니므로 운영 배포를 중단합니다.')
                    }
                }
                sh '''
                    set -eu
                    set +x
                    # Name 태그가 일치하는 실행 중인 EC2가 정확히 하나일 때만 배포합니다.
                    instance_id=$(aws ec2 describe-instances \
                        --filters Name=tag:Name,Values=wooriduri-python Name=instance-state-name,Values=running \
                        --query 'Reservations[].Instances[].InstanceId' --output text)
                    case "$instance_id" in
                        i-*) ;;
                        *) echo 'Python EC2를 찾지 못했습니다. Name 태그와 실행 상태를 확인하세요.'; exit 1 ;;
                    esac
                    case "$instance_id" in
                        *[!a-z0-9-]*) echo '대상이 여러 개이거나 인스턴스 ID가 잘못됐습니다.'; exit 1 ;;
                    esac
                    revision=$(git rev-parse HEAD)
                    encoded=$(base64 < scripts/deploy-ec2.sh | tr -d '[:space:]')
                    umask 077
                    printf '{"DocumentName":"AWS-RunShellScript","InstanceIds":["%s"],"Parameters":{"commands":["echo %s | base64 -d | bash -s -- %s"],"executionTimeout":["2400"]}}' \
                        "$instance_id" "$encoded" "$revision" > ssm-deploy.json
                    command_id=$(aws ssm send-command --cli-input-json file://ssm-deploy.json --query Command.CommandId --output text)
                    echo "Python deployment SSM command: $command_id"
                    for attempt in $(seq 1 540); do
                        status=$(aws ssm get-command-invocation --command-id "$command_id" --instance-id "$instance_id" --query Status --output text 2>/dev/null) || {
                            sleep 5
                            continue
                        }
                        case "$status" in
                            Success) echo 'Python EC2 deployment succeeded'; exit 0 ;;
                            Pending|InProgress|Delayed) sleep 5 ;;
                            *) echo "Python deployment failed: $status. Inspect the SSM command in AWS."; exit 1 ;;
                        esac
                    done
                    echo 'Stopped waiting; inspect the SSM command before retrying.'
                    exit 1
                '''
            }
        }
    }
    post {
        always { sh 'rm -f ssm-deploy.json' }
    }
}
