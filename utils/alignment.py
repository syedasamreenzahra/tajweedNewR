import os
import torch
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from pyctcdecode import build_ctcdecoder
import platform

# ================================
# ESPEAK CONFIG
# ================================

if platform.system() == "Windows":
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    ESPEAK_PATH = r"C:\Program Files\eSpeak NG"
    EspeakWrapper.set_library(os.path.join(ESPEAK_PATH, "libespeak-ng.dll"))
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(ESPEAK_PATH)
    os.environ["PHONEMIZER_ESPEAK_PATH"] = ESPEAK_PATH
    os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = os.path.join(ESPEAK_PATH, "libespeak-ng.dll")
    os.environ["PHONEMIZER_ESPEAK_DATA"] = os.path.join(ESPEAK_PATH, "espeak-ng-data")
    os.environ["ESPEAK_DATA_PATH"] = ESPEAK_PATH
else:
    # Linux - HuggingFace
    os.environ["PHONEMIZER_ESPEAK_PATH"] = "/usr/bin"
    os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1"

# ================================
# MODEL LOADING
# ================================

MODEL_ID = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading model...")

processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
model.to(device)
model.eval()

print("✅ Model loaded on:", device)

labels = processor.tokenizer.convert_ids_to_tokens(
    list(range(processor.tokenizer.vocab_size))
)
decoder = build_ctcdecoder(labels=labels, kenlm_model_path=None)

print("✅ Decoder ready")

# ================================
# MAIN FUNCTION
# ================================

def forced_align(audio_path):
    speech, sr = librosa.load(audio_path, sr=16000)
    inputs = processor(
        speech,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True
    )
    with torch.no_grad():
        logits = model(inputs.input_values.to(device)).logits

    logits_np = logits.cpu().detach().numpy()[0]
    decoded_string = decoder.decode(logits_np, beam_width=10)

    predicted_ids = torch.argmax(logits, dim=-1).squeeze()
    num_frames = logits.shape[1]
    detected_phonemes = decoded_string.split()

    return predicted_ids.cpu().numpy(), num_frames, detected_phonemes