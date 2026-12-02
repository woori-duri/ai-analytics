# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 문항별 재개 가능한 생성 진행률과 검증 손실을 기록하며 QLoRA 학습을 실행한다.
"""GPU가 있는 온프레미스 서버에서만 가져오는 학습 의존성."""

from __future__ import annotations

import csv
import base64
import json
from pathlib import Path
import time

from analytics.llm.dataset import prompt_text, sft_examples
from analytics.llm.evaluation import score_predictions


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 명시적 학습 GPU 허용 여부와 메모리 상한을 모델 로딩 전에 확인한다.
def prepare_gpu(allow_training_gpu: bool, memory_fraction: float, cpu_threads: int):
    if not 1 <= cpu_threads <= 2:
        raise ValueError("CPU 스레드는 1~2개여야 합니다.")
    if allow_training_gpu:
        if not 0 < memory_fraction <= .7:
            raise ValueError("GPU 메모리 상한은 0.7 이하입니다.")
    elif memory_fraction != .14:
        raise ValueError("학습 GPU 허용 옵션 없이는 memory fraction 0.14만 사용할 수 있습니다.")
    import torch
    import psutil
    torch.set_num_threads(cpu_threads)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 사용할 수 없습니다.")
    free, total = torch.cuda.mem_get_info()
    ram = psutil.virtual_memory()
    if ram.available < 2 * 1024**3:
        raise RuntimeError("시스템 RAM 여유가 2GiB 미만입니다.")
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    return torch, {"gpu_free_bytes_before": free, "gpu_total_bytes": total,
                   "ram_available_bytes_before": ram.available,
                   "ram_total_bytes": ram.total,
                   "memory_fraction": memory_fraction,
                   "note": "PyTorch allocator 한도이며 CUDA 전체 사용량을 보장하지 않습니다."}


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 기존 로컬 Qwen3 가중치를 재다운로드 없이 NF4로 로드한다.
def load_model(model_path: str, torch):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    path = Path(model_path).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"모델 디렉터리가 없습니다: {path}")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, quantization_config=quant,
        device_map={"": 0}, torch_dtype=dtype,
    )
    return model, tokenizer, dtype


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 생성 RNG를 복원하고 문항별 출력·속도·남은 시간을 표시하며 평가한다.
def evaluate(model, tokenizer, rows: list[dict], torch, max_new_tokens: int, seed: int,
             deterministic: bool = False, previous: list[dict] | None = None,
             rng_state: dict | None = None, on_prediction=None) -> tuple[list[dict], dict]:
    from transformers import set_seed
    from tqdm.auto import tqdm
    import psutil
    set_seed(seed)
    if rng_state is not None:
        torch.set_rng_state(torch.tensor(list(base64.b64decode(rng_state["cpu"])), dtype=torch.uint8))
        torch.cuda.set_rng_state_all([
            torch.tensor(list(base64.b64decode(state)), dtype=torch.uint8)
            for state in rng_state["cuda"]
        ])
    model.eval()
    process = psutil.Process()
    ram_before = process.memory_info().rss
    predictions = list(previous or [])
    if len(predictions) > len(rows) or any(item["id"] != rows[index]["id"]
                                            for index, item in enumerate(predictions)):
        raise ValueError("재개 문항의 순서가 평가 데이터와 다릅니다.")
    total_latency = sum(item["latency_seconds"] for item in predictions)
    with tqdm(total=len(rows), initial=len(predictions), unit="문항", dynamic_ncols=True,
              bar_format="{n_fmt}/{total_fmt} ({percentage:3.0f}%) |{bar}| {elapsed}<{remaining} {postfix}") as progress:
        for row in rows[len(predictions):]:
            progress.set_postfix_str(f"id={row['id']} avg={total_latency / len(predictions):.2f}s" if predictions else f"id={row['id']} avg=--")
            prompt = prompt_text(tokenizer, row["question"])
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                generation = ({"do_sample": False} if deterministic else
                              {"do_sample": True, "temperature": .7, "top_p": .8, "top_k": 20})
                output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                        **generation, pad_token_id=tokenizer.pad_token_id)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            generated = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True).strip()
            prediction = {
                "id": row["id"], "category": row["category"], "question": row["question"],
                "expected": row["expected"], "output": generated,
                "generated_tokens": int(output.shape[1] - inputs["input_ids"].shape[1]),
                "finish_reason": "eos" if output[0, -1].item() == tokenizer.eos_token_id else "length_or_other",
                "latency_seconds": elapsed,
                "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
                "source": "LOCAL_MODEL_NO_DB",
            }
            if on_prediction is not None:
                state = {"cpu": base64.b64encode(bytes(torch.get_rng_state().tolist())).decode("ascii"),
                         "cuda": [base64.b64encode(bytes(item.tolist())).decode("ascii")
                                  for item in torch.cuda.get_rng_state_all()]}
                on_prediction(prediction, state)
            predictions.append(prediction)
            total_latency += elapsed
            progress.update(1)
            progress.set_postfix_str(f"id={row['id']} avg={total_latency / len(predictions):.2f}s")
            del inputs, output
    metrics = score_predictions(rows, predictions)
    metrics["process_ram_bytes_before"] = ram_before
    metrics["process_ram_bytes_after"] = process.memory_info().rss
    metrics["system_ram_available_bytes_after"] = psutil.virtual_memory().available
    return predictions, metrics


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 검증 배치를 1개로 제한하고 손실만 수집하며 LoRA Adapter를 학습한다.
def train(model, tokenizer, train_rows: list[dict], validation_rows: list[dict],
          torch, output_dir: Path, settings: dict, smoke: bool) -> dict:
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer
    import psutil
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"기존 학습 결과를 덮어쓰지 않습니다: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_data = Dataset.from_list(sft_examples(tokenizer, train_rows, settings["max_length"]))
    valid_data = Dataset.from_list(sft_examples(tokenizer, validation_rows, settings["max_length"]))
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=settings["lora_rank"], lora_alpha=settings["lora_alpha"],
                      lora_dropout=settings["lora_dropout"], target_modules="all-linear",
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if not 0 < trainable < total:
        raise RuntimeError("LoRA 학습 파라미터 구성이 올바르지 않습니다.")
    args = SFTConfig(
        output_dir=str(output_dir / "trainer"),
        per_device_train_batch_size=settings["batch_size"],
        per_device_eval_batch_size=1,
        prediction_loss_only=True,
        gradient_accumulation_steps=settings["gradient_accumulation"],
        num_train_epochs=settings["epochs"], max_steps=1 if smoke else -1,
        learning_rate=settings["learning_rate"], max_length=settings["max_length"],
        completion_only_loss=True, packing=False, gradient_checkpointing=True,
        optim="paged_adamw_8bit", dataloader_num_workers=0,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        seed=settings["seed"], data_seed=settings["seed"],
        logging_strategy="steps", logging_steps=1, logging_first_step=True,
        save_strategy="no", eval_strategy="epoch", report_to="none", disable_tqdm=False,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_data,
                         eval_dataset=valid_data, processing_class=tokenizer)
    for index, sample in enumerate(trainer.train_dataset):
        labels = trainer.data_collator([sample])["labels"][0]
        if not (labels != -100).any().item():
            raise ValueError(f"학습 예제 {index}의 정답 토큰이 모두 마스킹되었습니다.")
    process = psutil.Process()
    ram_before = process.memory_info().rss
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    history = [entry for entry in trainer.state.log_history if "loss" in entry or "eval_loss" in entry]
    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "epoch", "loss", "eval_loss", "learning_rate"])
        writer.writeheader()
        for entry in history:
            writer.writerow({key: entry.get(key) for key in writer.fieldnames})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    training = [x for x in history if "loss" in x]
    validation = [x for x in history if "eval_loss" in x]
    ax.plot([x.get("step") for x in training], [x["loss"] for x in training], label="train")
    if validation:
        ax.plot([x.get("step") for x in validation], [x["eval_loss"] for x in validation], marker="o", label="validation")
        ax.legend()
    ax.set(xlabel="optimizer step", ylabel="training loss")
    fig.tight_layout()
    fig.savefig(output_dir / "training_loss.png", dpi=150)
    plt.close(fig)
    model.save_pretrained(output_dir / "adapter")
    (output_dir / "training_config.json").write_text(
        json.dumps({**settings, "smoke": smoke, "trainable_parameters": trainable,
                    "total_parameters": total, "trainable_ratio": trainable / total},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    usage = {
        "training_seconds": elapsed, "optimizer_steps": result.global_step,
        "epoch_losses": [{"epoch": x.get("epoch"), "validation_loss": x["eval_loss"]} for x in validation],
        "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
        "process_ram_bytes_before": ram_before,
        "process_ram_bytes_after": process.memory_info().rss,
        "system_ram_available_bytes_after": psutil.virtual_memory().available,
        "trainable_parameters": trainable, "total_parameters": total,
        "trainable_ratio": trainable / total,
    }
    (output_dir / "resource_usage.json").write_text(
        json.dumps(usage, ensure_ascii=False, indent=2), encoding="utf-8")
    return usage
