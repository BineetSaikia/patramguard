import hashlib, json, os, torch

MODEL_ID = "bharatgenai/Patram1.5-7B"
model = processor = None

def load():
    global model, processor
    from transformers import AutoModelForImageTextToText
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    token = os.environ.get("HF_TOKEN")
    P = get_class_from_dynamic_module("processing_patram15.Patram15Processor", MODEL_ID, token=token)
    processor = P.from_pretrained(MODEL_ID, trust_remote_code=True, token=token)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, trust_remote_code=True, token=token,
        torch_dtype=torch.float16, device_map="auto").eval()

def read(image, prompt, max_new_tokens=1024):
    image = image.convert("RGB")
    key = hashlib.sha256(image.tobytes() + f"{image.size}{prompt}{max_new_tokens}".encode()).hexdigest()
    path = f"cache/{key}.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if model is None:
        load()
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=[image], return_tensors="pt")
    inputs = {k: v.to(model.device, torch.float16) if v.is_floating_point() else v.to(model.device)
              for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    answer = processor.post_process_image_text_to_text(out[:, inputs["input_ids"].shape[1]:])[0].strip()
    os.makedirs("cache", exist_ok=True)
    with open(path, "w") as f:
        json.dump(answer, f)
    return answer
