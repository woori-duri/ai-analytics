# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 로컬 Qwen3와 v2 Adapter를 한 번 로드해 동일한 비사고형 프롬프트로 결정적 JSON을 생성한다.
"""별도 추론 앱에서만 사용하는 GPU 모델 수명 관리."""

from __future__ import annotations

import os
from pathlib import Path

from analytics.llm.dataset import prompt_text
from analytics.llm.runtime import load_model, prepare_gpu


class ModelService:
    def __init__(self):
        self.status = "loading"
        self.model = None
        self.tokenizer = None
        self.torch = None
        self.model_name = "Qwen3-1.7B"
        self.model_version = None

    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 환경변수의 로컬 모델과 Adapter를 제한된 GPU 메모리로 한 번만 로드한다.
    def load(self):
        try:
            model_path = Path(os.environ["AI_MODEL_PATH"]).expanduser()
            adapter_path = Path(os.environ["AI_ADAPTER_PATH"]).expanduser()
            if not adapter_path.is_dir():
                raise FileNotFoundError("LLM Adapter 디렉터리가 없습니다.")
            fraction = float(os.getenv("AI_INFERENCE_MEMORY_FRACTION", "0.5"))
            threads = int(os.getenv("AI_CPU_THREADS", "1"))
            torch, _ = prepare_gpu(True, fraction, threads)
            model, tokenizer, _ = load_model(str(model_path), torch)
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
            self.model.eval()
            self.tokenizer = tokenizer
            self.torch = torch
            self.model_version = adapter_path.parents[1].name
            self.status = "ready"
        except Exception:
            self.status = "failed"
            raise

    # 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 평가와 같은 시스템 프롬프트·비사고형 템플릿·결정적 생성 옵션으로 한 응답을 만든다.
    def generate(self, question: str) -> str:
        if self.status != "ready":
            raise RuntimeError("LLM이 준비되지 않았습니다.")
        prompt = prompt_text(self.tokenizer, question)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                         pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()
