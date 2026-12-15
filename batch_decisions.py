"""Run text-only Decisions from API requests or single-turn SFT messages."""

import argparse
import json
import os
from pathlib import Path
import string
import sys
from time import perf_counter

import torch

from block_bidi_infer_patch import MODES, attention_mask, validate_model
from mask_boundary import QUESTION_SEP, split_index


NON_THINKING_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def question_prompt(spec, allow_unverified_types=False):
    kind = spec["type"]
    instructions = spec.get("instructions")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("each question requires non-empty instructions")
    criteria = spec.get("criteria")
    if kind in {"noul", "score"} and not allow_unverified_types:
        raise ValueError(f"{kind} training format unverified; use --allow-unverified-types for a serving-format probe")
    if kind == "choice":
        if not isinstance(criteria, dict) or not 1 <= len(criteria) <= 26:
            raise ValueError("choice needs 1 to 26 named criteria with this template")
        keys = list(criteria)
        labels = list(string.ascii_uppercase[:len(keys)])
        option_lines = [
            f"    {label}: {key}: {criteria[key]}" if criteria[key] else f"    {label}: {key}"
            for key, label in zip(keys, labels)
        ]
        lines = ["question:", "  type: choice", "  instructions:"]
        lines.extend(f"    {line}" for line in instructions.splitlines())
        lines.extend(["    Answer with the letter of one option only.", "  criteria:", *option_lines])
        return "\n".join(lines), keys, labels
    elif kind == "noul":
        if criteria is None:
            criteria = {}
        if not isinstance(criteria, dict) or not criteria.keys() <= {"true", "false"}:
            raise ValueError("noul criteria must be an object with true and/or false")
        keys = labels = ["yes", "no"]
        option_lines = [
            f"{label}: {criteria[side]}" if criteria.get(side) else label
            for label, side in zip(labels, ("true", "false"))
        ]
        instruction = "Answer with yes or no only."
    elif kind == "score":
        if not isinstance(criteria, list) or not 2 <= len(criteria) <= 10:
            raise ValueError("score needs an ordered list of 2 to 10 levels")
        keys = labels = list(string.digits[:len(criteria)])
        option_lines = [f"{label}: {level}" for label, level in zip(labels, criteria)]
        instruction = "Answer with the number of one level only."
    else:
        raise ValueError(f"unsupported question type: {kind!r}")
    return "\n".join([f"Question: {instructions}", *option_lines, instruction]), keys, labels


def prepare(request, qid, allow_unverified_types=False):
    """Separate scoring data from the user text before applying the chat template."""
    if "messages" in request:
        messages = request["messages"]
        if not isinstance(messages, list) or not all(
            isinstance(m, dict) and isinstance(m.get("content"), str) for m in messages
        ):
            raise ValueError("messages must contain text messages")
        roles = [m.get("role") for m in messages]
        system = None
        if roles[:1] == ["system"]:
            system = messages[0]["content"]
            messages, roles = messages[1:], roles[1:]
        if roles not in (["user"], ["user", "assistant"]):
            raise ValueError("expected a single user and optional assistant answer")
        content = messages[0]["content"]
        gold = messages[1]["content"] if len(messages) == 2 else None
        if not content.startswith("state:\n") or content.count(QUESTION_SEP) != 1:
            raise ValueError("expected state and one V2 question separator")
        question = content.split(QUESTION_SEP)[1]
        header, sep, options = question.partition("\n  criteria:\n")
        if not header.startswith("choice\n  instructions:\n") or not sep:
            raise ValueError("messages require a V2 choice with instructions and criteria")
        lines = options.splitlines()
        labels = list(string.ascii_uppercase[:len(lines)])
        if not labels or len(labels) != len(lines) or any(
            not line.startswith(f"    {label}: ") or not line.partition(": ")[2].strip()
            for label, line in zip(labels, lines)
        ):
            raise ValueError("expected consecutive non-empty criteria A: through Z:")
        return content, system, "choice", labels, labels, gold

    spec = request["questions"][qid]
    if not isinstance(spec, dict):
        raise ValueError("question must be an object")
    question, keys, labels = question_prompt(spec, allow_unverified_types)
    state = request["state"]
    if not isinstance(state, str):
        state = json.dumps(state, ensure_ascii=False)
    if spec["type"] == "choice":
        state = "state:\n" + state
    return (f"{state}\n\n{question}", request.get("instructions"), spec["type"], keys, labels,
            request.get("expected", {}).get(qid))


def render(tokenizer, content, labels, system=None, chat_template=None, *, ministral=False):
    if any(token in content or token in (system or "") for token in tokenizer.all_special_tokens):
        raise ValueError("prompt content contains tokenizer control tokens")
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": content})
    prompt = tokenizer.apply_chat_template(
        messages, chat_template=chat_template, tokenize=False,
        enable_thinking=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded.input_ids
    forbidden = set(tokenizer.all_special_ids)
    if ministral:
        added = tokenizer.get_added_vocab()
        if not prompt.endswith("[/INST]") or ids[-1:] != [added.get("[/INST]")]:
            raise ValueError("Ministral requires a chat template ending with the [/INST] token")
        forbidden.update(added.values())
    elif not prompt.endswith(NON_THINKING_SUFFIX):
        raise ValueError("chat template did not produce the Qwen non-thinking answer prefix")
    if tokenizer.apply_chat_template(
        messages, chat_template=chat_template, tokenize=True, return_dict=False,
        enable_thinking=False, add_generation_prompt=True,
    ) != ids:
        raise ValueError("chat template token IDs differ from rendered prompt encoding")
    candidates = []
    for label in labels:
        extended = tokenizer.encode(prompt + label, add_special_tokens=False)
        if len(extended) != len(ids) + 1 or extended[:-1] != ids:
            raise ValueError(f"label {label!r} does not append exactly one token at the answer position")
        token_id = extended[-1]
        if token_id in forbidden or tokenizer.decode(
            [token_id], clean_up_tokenization_spaces=False,
        ) != label:
            raise ValueError(f"label {label!r} did not encode as an independent answer token")
        candidates.append(token_id)
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate labels must have distinct token IDs")
    return prompt, ids, encoded.offset_mapping, candidates


def readout(kind, keys, candidate_logits):
    logits = candidate_logits.float()
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite candidate logits")
    probs = logits.softmax(dim=-1)
    values = probs.tolist()
    top = max(range(len(keys)), key=values.__getitem__)
    result = {"probabilities": dict(zip(keys, values)), "top_candidate": keys[top]}
    if kind == "noul":
        result["noul"] = values[0]
        return result
    k = len(keys)
    chance = probs.new_tensor(1 / k)
    result["confidence"] = 1.0 if k == 1 else ((probs[top] - chance) / (1 - chance)).clamp(0, 1).item()
    if kind == "score":
        result["score"] = probs.dot(torch.arange(k, dtype=torch.float32, device=probs.device)).item()
    else:
        result["choice"] = keys[top]
    return result


@torch.inference_mode()
def forward(model, ids, candidates, position, mode, boundary):
    embedding = model.get_input_embeddings().weight
    input_ids = torch.tensor([ids], device=embedding.device)
    mask = attention_mask(input_ids, mode, embedding.dtype, boundary)
    logits = model(
        input_ids=input_ids, attention_mask=mask, use_cache=False,
        logits_to_keep=torch.tensor([position], device=embedding.device),
    ).logits[0, 0]
    return logits[candidates].float().cpu()


def evaluate(model, tokenizer, request, qid, mode, args, row):
    content, system, kind, keys, labels, gold = prepare(request, qid, args.allow_unverified_types)
    if gold is not None:
        gold = str(gold)
        if gold not in keys:
            raise ValueError(f"expected answer {gold!r} is not a candidate")
    prompt, ids, offsets, candidates = render(
        tokenizer, content, labels, system or args.system, args.template_text,
        ministral=model.config.model_type == "ministral3",
    )
    position = len(ids) - 1
    row["input_tokens"] = len(ids)
    if args.debug:
        row.update(prompt=prompt, input_ids=ids, readout_position=position,
                   candidate_labels=dict(zip(keys, labels)), candidate_token_ids=dict(zip(keys, candidates)))
    boundary = None
    if mode == "block_bidi" or args.debug:
        boundary = split_index(prompt, content, offsets, ids, tokenizer,
                               default="offset" if kind == "choice" else "marker")
    if args.debug:
        row["block_boundary"] = boundary
    started = perf_counter()
    logits = forward(model, ids, candidates, position, mode, boundary)
    row["inference_ms"] = (perf_counter() - started) * 1000
    row.update(type=kind, **readout(kind, keys, logits))
    if args.debug:
        row["candidate_logits"] = dict(zip(keys, logits.tolist()))
    if gold is not None:
        row.update(expected=gold, correct=row["top_candidate"] == gold)


def requests(source):
    for line_number, line in enumerate(source, 1):
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("expected a JSON object")
            if request.get("images") or request.get("videos"):
                raise ValueError("only text input is supported")
            if (request.get("chat_template_kwargs") or {}).get("enable_thinking"):
                raise ValueError("thinking must be disabled")
            if "messages" in request:
                if "questions" in request or "state" in request:
                    raise ValueError("expected text-only SFT or Decisions, not mixed input")
                yield line_number, str(request.get("id", line_number)), request
                continue
            if "state" not in request:
                raise ValueError("request requires state")
            if not isinstance(request.get("questions"), dict) or not request["questions"]:
                raise ValueError("request requires a non-empty questions object")
            if not isinstance(request.get("expected", {}), dict):
                raise ValueError("expected must map question IDs to gold candidates")
            if request.get("instructions") is not None and not isinstance(request["instructions"], str):
                raise ValueError("request instructions must be a string")
        except (ValueError, AttributeError) as exc:
            yield line_number, None, {"error": str(exc)}
            continue
        for qid in request["questions"]:
            yield line_number, qid, request


def load_model(args, *, tensor_parallel=False):
    import transformers

    if transformers.__version__ != "5.14.1":
        raise RuntimeError(f"expected Transformers 5.14.1, got {transformers.__version__}")
    if args.device.split(":")[0] == "npu":
        import torch_npu  # Registers the NPU device.
    device = torch.device(args.device)
    config = transformers.AutoConfig.from_pretrained(args.model, local_files_only=True)
    if config.model_type == "mistral3" and config.get_text_config().model_type == "ministral3":
        config = config.get_text_config()
    architectures = {
        "ministral3": transformers.Ministral3ForCausalLM,
        "qwen3_5": transformers.Qwen3_5ForConditionalGeneration,
        "qwen3_5_text": transformers.Qwen3_5ForCausalLM,
    }
    if config.model_type not in architectures:
        raise ValueError(f"unsupported model type {config.model_type!r}")
    dtype = getattr(torch, args.dtype) if args.dtype != "auto" else config.get_text_config().dtype
    placement = {"tp_plan": "auto"} if tensor_parallel else {"device_map": {"": str(device)}}
    tokenizer_kwargs = {}
    if config.model_type == "ministral3":
        # Official shards and newer HF exports use different language tower prefixes.
        placement["key_mapping"] = {
            r"^language_model\.": "",
            r"^model\.language_model\.": "model.",
        }
        tokenizer_kwargs["fix_mistral_regex"] = True
    model, loading = architectures[config.model_type].from_pretrained(
        args.model, config=config, local_files_only=True, dtype=dtype or "auto",
        attn_implementation="eager", output_loading_info=True, **placement,
    )
    for field in ("missing_keys", "mismatched_keys", "error_msgs"):
        if loading.get(field):
            raise RuntimeError(f"checkpoint load has {field}: {list(loading[field])[:8]}")
    model.eval()
    validate_model(model)
    if tensor_parallel and (model._tp_size != torch.distributed.get_world_size() or not model._tp_plan):
        raise RuntimeError("the model did not load with the requested tensor-parallel plan")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.tokenizer or args.model, local_files_only=True, **tokenizer_kwargs,
    )
    if not tokenizer.is_fast:
        raise ValueError("a fast tokenizer is required to map the marker to token offsets")
    return model, tokenizer


def run_batch(args, rank):
    summary = {mode: {"labeled": 0, "correct": 0, "errors": 0} for mode in args.mask_mode}
    with args.input.open(encoding="utf-8") as source:
        model, tokenizer = load_model(args, tensor_parallel=args.tp)
        output_path = args.output if rank == 0 else Path(os.devnull)
        with output_path.open("w", encoding="utf-8") as output:
            for line, qid, request in requests(source):
                for mode, counts in summary.items():
                    row = dict(line=line, question_id=qid, mask_mode=mode, input_tokens=None,
                               inference_ms=None, error=None)
                    try:
                        if qid is None:
                            raise ValueError(request["error"])
                        evaluate(model, tokenizer, request, qid, mode, args, row)
                    except (ValueError, KeyError, TypeError, RuntimeError, IndexError) as exc:
                        if args.tp and isinstance(exc, RuntimeError):
                            raise
                        row["error"] = f"{type(exc).__name__}: {exc}"
                        counts["errors"] += 1
                    if row["error"] is None and "correct" in row:
                        counts["labeled"] += 1
                        counts["correct"] += int(row["correct"])
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=output, flush=True)
    for counts in summary.values():
        counts["accuracy"] = counts["correct"] / counts["labeled"] if counts["labeled"] else None
    if rank == 0:
        print(json.dumps(summary), file=sys.stderr)
    return int(any(counts["errors"] for counts in summary.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local checkpoint directory")
    parser.add_argument("--tokenizer", help="local tokenizer directory (defaults to --model)")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--mask-mode", choices=MODES, nargs="+", default=["block_bidi"])
    parser.add_argument("--chat-template", type=Path)
    parser.add_argument("--system", help="system instruction, if used during training")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--allow-unverified-types", action="store_true")
    parser.add_argument("--tp", action="store_true", help="use Transformers native TP with single-node torchrun on NPU")
    parser.add_argument("--deterministic", action="store_true", help="enable deterministic PyTorch and HCCL algorithms")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve() or (args.output.exists() and args.input.samefile(args.output)):
        parser.error("--input and --output must be different files")
    args.template_text = args.chat_template.read_text(encoding="utf-8") if args.chat_template else None
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    if args.tp and (world_size < 2 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != world_size
                    or args.device != "npu"):
        parser.error("--tp requires single-node torchrun with at least two ranks and --device npu")
    if world_size > 1 and not args.tp:
        parser.error("multiple torchrun ranks require --tp")
    if args.deterministic:
        os.environ["HCCL_DETERMINISTIC"] = "true"
        torch.use_deterministic_algorithms(True)
    if not args.tp:
        return run_batch(args, rank=0)

    import torch_npu  # Registers NPU and HCCL.

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    if torch.npu.device_count() != world_size:
        parser.error("visible NPU count must match torchrun --nproc-per-node")
    torch.distributed.init_process_group("hccl")
    try:
        return run_batch(args, rank)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
