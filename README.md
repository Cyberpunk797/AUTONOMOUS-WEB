# Autonomous Web

Autonomous Web Studio is a local workbench for building site previews(INITIAL SKELETON) and reviewing C and C++ code. It includes secure coding examples, a searchable knowledge base, and a LangGraph workflow for reviewing and repairing C code.

## Run locally

From the project directory, install the core Python dependency and start Studio.

```sh
python -m pip install -r requirements.txt
python scripts/run_studio.py
```

Open `http://127.0.0.1:8080` if the browser does not open automatically. C compilation and executable C tests require `gcc` or `clang` on `PATH`. Some examples also require SQLite development headers and libraries. Only execute code you trust.

The rules-based review uses the core install. Datasets, experiment reports, and generated review files are kept locally.

## Run the trained models

Install the model dependencies from the project directory. Use Python 3.11 or newer with a PyTorch build available for your platform.

```sh
python -m pip install -r requirements-model.txt
```

Choose a model in the Studio **Detection mode** menu:

- **Hybrid** or **Neural · CodeBERT LoRA** uses the project's trained adapter included in this repository. Download Microsoft's base CodeBERT weights once into the Hugging Face cache. Scoring runs locally after that. [Base model files](https://huggingface.co/microsoft/codebert-base/tree/3b0952feddeffad0063f274080e3c23d75e7eb39)

  ```sh
  hf download microsoft/codebert-base config.json pytorch_model.bin --revision 3b0952feddeffad0063f274080e3c23d75e7eb39
  ```

- **Neural · retrained CodeBERT (512 tokens)** loads the complete trained model. Download `codebert-full-v1.zip` from the [CodeBERT checkpoints release](https://github.com/Cyberpunk797/AUTONOMOUS-WEB/releases/tag/codebert-models-v1) and extract its contents into `.artifacts/codebert_accuracy_full/` in the project directory. Confirm that `model.safetensors` is directly inside that directory, alongside `config.json`, `tokenizer.json`, and `tokenizer_config.json`. This model runs without a separate base model download.

CodeBERT scores code for defects. The **Repair code** button uses a separate local Ollama coding model for custom code, which you can configure in Studio settings.

## Project layout

- `ui/` contains the Studio interface.
- `ai/agent/` contains the graph, review workflow, and site builder.
- `ai/defect/` contains defect detection, training, and evaluation code.
- `ai/rag/` contains the secure coding knowledge base and retrieval code.
- `scripts/` contains the local server and research utilities.
- `tests/` contains the project's tests.
