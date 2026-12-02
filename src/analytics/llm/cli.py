# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 조건 검증 후 재개 가능한 Validation·Test 평가와 기존 학습 명령을 제공한다.
"""python -m analytics.llm.cli 명령 진입점."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analytics.llm.contracts import execute_mock
from analytics.llm.dataset import load_splits, token_lengths
from analytics.llm.evaluation import (append_evaluation_checkpoint, compare_metrics,
                                      evaluation_identity, open_evaluation_checkpoint)


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: GPU 사용 허용과 실험 경로를 포함한 단계별 CLI 인자를 정의한다.
def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser()
    sub = command.add_subparsers(dest="stage", required=True)
    for name in ("validate-data", "check-tokens", "mock", "baseline", "smoke-train", "train",
                 "finetuned", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--data-dir", default="data/llm")
        if name == "mock":
            p.add_argument("--request", required=True, help="JSON 응답 객체")
        if name == "check-tokens":
            p.add_argument("--model-path", required=True)
        if name in {"baseline", "smoke-train", "train", "finetuned", "compare"}:
            p.add_argument("--run-dir", required=True)
        if name in {"baseline", "smoke-train", "train", "finetuned"}:
            p.add_argument("--model-path", required=True)
            p.add_argument("--allow-training-gpu", action="store_true")
            p.add_argument("--memory-fraction", type=float, default=.14)
            p.add_argument("--cpu-threads", type=int, default=1)
            p.add_argument("--seed", type=int, default=42)
        if name in {"baseline", "finetuned"}:
            p.add_argument("--max-new-tokens", type=int, default=256)
            p.add_argument("--eval-split", choices=("validation", "test"), default="test")
            p.add_argument("--deterministic", action="store_true")
            p.add_argument("--resume", action="store_true")
        if name == "compare":
            p.add_argument("--eval-split", choices=("validation", "test"), default="test")
        if name in {"smoke-train", "train"}:
            p.add_argument("--epochs", type=float, default=2)
            p.add_argument("--learning-rate", type=float, default=2e-4)
            p.add_argument("--batch-size", type=int, default=1)
            p.add_argument("--gradient-accumulation", type=int, default=4)
            p.add_argument("--max-length", type=int, default=512)
            p.add_argument("--lora-rank", type=int, default=8)
            p.add_argument("--lora-alpha", type=int, default=16)
            p.add_argument("--lora-dropout", type=float, default=.05)
    return command


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 기존 결과를 보호하며 예측과 측정 지표를 실험별 파일로 저장한다.
def save_evaluation(run_dir: Path, prefix: str, predictions: list[dict], metrics: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = [run_dir / f"{prefix}_predictions.jsonl", run_dir / f"{prefix}_metrics.json"]
    if any(path.exists() for path in paths):
        raise FileExistsError(f"{prefix} 평가 결과가 이미 존재합니다: {run_dir}")
    with paths[0].open("x", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions)
    with paths[1].open("x", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 요청한 단계를 독립 실행하고 실제 GPU가 필요한 작업만 모델을 로드한다.
def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.stage == "mock":
        print(json.dumps(execute_mock(args.request), ensure_ascii=False, indent=2))
        return
    if args.stage == "compare":
        compare_metrics(args.run_dir, args.eval_split)
        print(f"비교 결과 저장: {args.run_dir}")
        return
    splits = load_splits(args.data_dir)
    if args.stage == "validate-data":
        print(json.dumps({key: len(value) for key, value in splits.items()}))
        return
    if args.stage == "check-tokens":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(Path(args.model_path).expanduser(), local_files_only=True)
        print(json.dumps({part: token_lengths(tokenizer, items) for part, items in splits.items()}, ensure_ascii=False))
        return
    run_dir = Path(args.run_dir).expanduser()
    if args.stage in {"baseline", "finetuned"}:
        prefix = args.stage if args.eval_split == "test" else f"{args.stage}_validation"
        print(f"{prefix}: 모델·데이터·프롬프트·생성 설정 확인 중", flush=True)
        generation = ({"do_sample": False} if args.deterministic else
                      {"do_sample": True, "temperature": .7, "top_p": .8, "top_k": 20})
        adapter = run_dir / "train" / "adapter" if args.stage == "finetuned" else None
        identity = evaluation_identity(splits[args.eval_split], args.model_path, adapter,
                                       args.eval_split, args.seed, args.max_new_tokens, generation)
        partial, previous, rng_state = open_evaluation_checkpoint(
            run_dir, prefix, splits[args.eval_split], identity, args.resume)
        print(f"{prefix}: {len(previous)}/{len(splits[args.eval_split])} 문항부터 평가", flush=True)
    from analytics.llm.runtime import evaluate, load_model, prepare_gpu, train
    torch, resources = prepare_gpu(args.allow_training_gpu, args.memory_fraction,
                                   args.cpu_threads)
    model, tokenizer, dtype = load_model(args.model_path, torch)
    if args.stage in {"smoke-train", "train"}:
        settings = {
            "epochs": args.epochs, "learning_rate": args.learning_rate,
            "batch_size": args.batch_size, "gradient_accumulation": args.gradient_accumulation,
            "max_length": args.max_length, "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha, "lora_dropout": args.lora_dropout,
            "seed": args.seed, "compute_dtype": str(dtype), **resources,
        }
        output = run_dir / ("smoke" if args.stage == "smoke-train" else "train")
        result = train(model, tokenizer, splits["train"], splits["validation"],
                       torch, output, settings, args.stage == "smoke-train")
        print(json.dumps({"output": str(output), **result}, ensure_ascii=False))
        return
    if args.stage == "finetuned":
        from peft import PeftModel
        adapter = run_dir / "train" / "adapter"
        if not adapter.is_dir():
            raise FileNotFoundError(f"본학습 Adapter가 없습니다: {adapter}")
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    predictions, metrics = evaluate(model, tokenizer, splits[args.eval_split], torch,
                                    args.max_new_tokens, args.seed, args.deterministic,
                                    previous, rng_state,
                                    lambda prediction, state: append_evaluation_checkpoint(partial, prediction, state))
    metrics["model_path"] = str(Path(args.model_path).expanduser())
    metrics["adapter_path"] = str(run_dir / "train" / "adapter") if args.stage == "finetuned" else None
    metrics["seed"] = args.seed
    metrics["max_new_tokens"] = args.max_new_tokens
    metrics["generation"] = generation
    metrics["eval_split"] = args.eval_split
    metrics["test_sha256"] = hashlib.sha256(
        json.dumps(splits[args.eval_split], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    metrics["contract_sha256"] = hashlib.sha256(
        Path(__file__).with_name("contracts.py").read_bytes()
    ).hexdigest()
    metrics["resources_before"] = resources
    if args.stage == "finetuned":
        trained = json.loads((run_dir / "train" / "training_config.json").read_text(encoding="utf-8"))
        usage = json.loads((run_dir / "train" / "resource_usage.json").read_text(encoding="utf-8"))
        metrics["trainable_parameters"] = trained["trainable_parameters"]
        metrics["total_parameters"] = trained["total_parameters"]
        metrics["trainable_ratio"] = trained["trainable_ratio"]
        metrics["validation_loss_by_epoch"] = usage["epoch_losses"]
    else:
        metrics["trainable_parameters"] = 0
        metrics["total_parameters"] = sum(p.numel() for p in model.parameters())
        metrics["trainable_ratio"] = 0.0
        metrics["validation_loss_by_epoch"] = None
    save_evaluation(run_dir, prefix, predictions, metrics)
    print(json.dumps({"output": str(run_dir), "stage": args.stage,
                      "latency_seconds": metrics["latency_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
