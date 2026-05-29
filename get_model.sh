#!/usr/bin/env bash
set -e

MODEL_DIR="models"

PHI_MODEL_FILE="Phi-3-mini-4k-instruct-Q3_K_M.gguf"
MISTRAL_Q4_FILE="mistral-7b-instruct-v0.2.Q4_K_M.gguf"
MISTRAL_Q5_FILE="mistral-7b-instruct-v0.2.Q5_K_M.gguf"

PHI_PATH="$MODEL_DIR/$PHI_MODEL_FILE"
MISTRAL_Q4_PATH="$MODEL_DIR/$MISTRAL_Q4_FILE"
MISTRAL_Q5_PATH="$MODEL_DIR/$MISTRAL_Q5_FILE"

echo "==> Activating venv..."
source venv/bin/activate

echo "==> Installing deps..."
pip install --quiet "huggingface_hub<1.0" hf_transfer

echo "==> Enable fast download..."
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "==> Create model dir..."
mkdir -p "$MODEL_DIR"

download_phi() {
    echo "==> Downloading Phi-3 GGUF..."
    wget -q --show-progress \
        https://huggingface.co/TheBloke/Phi-3-mini-4k-instruct-GGUF/resolve/main/$PHI_MODEL_FILE \
        -O "$PHI_PATH"
}

download_mistral_q4() {
    echo "==> Downloading Mistral Q4..."
    wget -q --show-progress \
        https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/$MISTRAL_Q4_FILE \
        -O "$MISTRAL_Q4_PATH"
}

download_mistral_q5() {
    echo "==> Downloading Mistral Q5..."
    wget -q --show-progress \
        https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/$MISTRAL_Q5_FILE \
        -O "$MISTRAL_Q5_PATH"
}

echo "==> Checking Phi model..."
if [ -f "$PHI_PATH" ]; then
    echo "Phi exists"
    ls -lh "$PHI_PATH"
else
    download_phi
fi

echo "==> Checking Mistral Q4..."
if [ -f "$MISTRAL_Q4_PATH" ]; then
    echo "Mistral Q4 exists"
    ls -lh "$MISTRAL_Q4_PATH"
else
    download_mistral_q4
fi

echo "==> Checking Mistral Q5..."
if [ -f "$MISTRAL_Q5_PATH" ]; then
    echo "Mistral Q5 exists"
    ls -lh "$MISTRAL_Q5_PATH"
else
    download_mistral_q5
fi

echo "==> Final check..."
ls -lh "$MODEL_DIR"

echo "==> Done"