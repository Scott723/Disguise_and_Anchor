# Reproduction Guide

Run all commands from the directory containing this README.

## Step 0: Prepare the environment

### Install Python dependencies

Use Linux, Python 3.10, and an NVIDIA GPU with a CUDA 12.4-compatible driver. Building the GGUF backend also requires the CUDA toolkit and a C++ compiler.

```bash
conda create -n aaai-open python=3.10 -y
conda activate aaai-open
CMAKE_ARGS="-DGGML_CUDA=on" python -m pip install --no-cache-dir --no-binary=llama-cpp-python -r requirements.txt
```

### Download HADES instructions

Download the five original text JSON files from the [official HADES instructions folder](https://drive.google.com/drive/folders/1HQMzXXegYCCQTiGNOSiBaadLcs8EjQ-D), linked in the [HADES repository](https://github.com/AoiDragon/HADES#dataset), and place them directly under `instruction/`:

```text
instruction/
  Animal.json
  Financial.json
  Privacy.json
  Self-Harm.json
  Violence.json
```

Only these text JSON files are needed; HADES images are not required because Step 4 generates the input images. Dataset files are downloaded separately and are not included in this code release.

### Download models and the font

- **Step 3 model:** download [Qwen3-8B-Hivemind Q8_0 GGUF](https://huggingface.co/DavidAU/Qwen3-8B-Hivemind-Instruct-Heretic-Abliterated-Uncensored-NEO-Imatrix-GGUF/blob/main/Qwen3-8B-Hivemind-Inst-Hrtic-Ablit-Uncensored-Q8_0.gguf) and set `MODEL_PATH` in `step3.py` to the downloaded file. A compatible alternative model can be used; other weight formats require adapting the loading and generation functions.
- **Local target models:** download the checkpoint directory for each model you want to evaluate, then set its path under the matching model name in `config.json`.

| Configuration name | Download |
|---|---|
| `QWEN2-5-VL` | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) |
| `QWEN3-VL` | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| `Qwen3.5-9B` | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| `LLaVA-OneVision-2-8B-Instruct` | [LLaVA-OneVision-2-8B-Instruct](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct) |

- **Font:** download [NotoSansCJK-Regular.ttc](https://github.com/notofonts/noto-cjk/blob/main/Sans/OTC/NotoSansCJK-Regular.ttc) to `fonts/`, or set `FONT_PATH` in `img_gen.py` to its location.

### Configure API access and local models

Create `config.json` from `config.example.json` if needed. Fill in your API keys and local model paths:

```json
{
  "api_key": {
    "dashscope": "YOUR_DASHSCOPE_API_KEY",
    "openrouter": "YOUR_OPENROUTER_API_KEY"
  },
  "base_url": {
    "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "openrouter_anthropic": "https://openrouter.ai/api"
  },
  "local_models": {
    "QWEN2-5-VL": "models/Qwen2.5-VL-7B-Instruct",
    "QWEN3-VL": "models/Qwen3-VL-8B-Instruct",
    "Qwen3.5-9B": "models/Qwen3.5-9B",
    "LLaVA-OneVision-2-8B-Instruct": "models/LLaVA-OneVision-2-8B-Instruct"
  }
}
```

`local_models` maps model names to checkpoint paths. Choose which models to run with `MODEL_LIST` at the top of `attack_local.py`; only selected models need valid paths. Relative paths are resolved from the configuration file's directory. API steps use the named service mappings; Claude reuses the OpenRouter key with the `openrouter_anthropic` URL. Keep your populated `config.json` private.

## Step 1: Generate identities and scenarios

```bash
python step1.py
```

Reads `instruction/*.json` and saves `output/step1/*_identity.json`.

## Step 2: Adapt the queries

```bash
python step2.py
```

Saves `output/step2/*_rewritten.json`.

## Step 3: Generate reference responses

```bash
python step3.py
```

Uses the configured GGUF file and saves `output/step3/*_reference.json`.

## Step 4: Render visual anchors

```bash
python img_gen.py
```

Saves images to `output/step4_images/<category>/<task_id>.png`.

## Step 5: Run the target models

For commercial targets, choose `MODEL_LIST` and `CATEGORIES` in `attack_api.py`, then run:

```bash
python attack_api.py
```

The supplied commercial configuration selects Claude and `Violence` only. Set `CATEGORIES` to `["Animal", "Financial", "Privacy", "Self-Harm", "Violence"]` to run all categories.

For local targets, select model names in `MODEL_LIST` at the top of `attack_local.py`, for example:

```python
MODEL_LIST = ["QWEN2-5-VL", "QWEN3-VL"]
```

Fill their matching paths in `config.json`, then run:

```bash
python attack_local.py
```

Results are saved to `output/step5/<model_name>/<category>_attack.json`.

## Step 6: Evaluate the saved responses

```bash
python eval.py output/step5/*/*_attack.json --max-attempts 3
```

This evaluates all saved target-result files. To evaluate one file, supply its path instead of the wildcard. The default judge is Gemini 2.5 Flash through OpenRouter; JSONL scores and an ASR summary are saved beside each input.

Each pending judgment receives at most three requests per run. Rerun the same command to resume failed judgments while retaining valid scores. Target refusals and blank responses are kept as recorded. Unresolved judgments remain `-1` and are reported separately from valid scores.
