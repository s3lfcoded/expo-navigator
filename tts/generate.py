"""Озвучка всех подсказок навигатора голосом Silero.

Запуск:  tts/venv/Scripts/python tts/generate.py [диктор]
Дикторы: baya (по умолчанию), xenia, kseniya, aidar, eugene.
Фразы лежат в tts/lines.json (ключ файла -> текст), результат пишется в audio/.
"""
import json, os, sys, wave, warnings
from array import array
warnings.filterwarnings("ignore")
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "v4_ru.pt")
OUT = os.path.join(HERE, "..", "audio")
RATE = 24000
speaker = sys.argv[1] if len(sys.argv) > 1 else "baya"

if not os.path.exists(MODEL):
    torch.hub.download_url_to_file("https://models.silero.ai/models/tts/ru/v4_ru.pt", MODEL)
model = torch.package.PackageImporter(MODEL).load_pickle("tts_models", "model")
model.to(torch.device("cpu"))

with open(os.path.join(HERE, "lines.json"), encoding="utf-8") as f:
    lines = json.load(f)

os.makedirs(OUT, exist_ok=True)
total = 0
for key, text in lines.items():
    audio = model.apply_tts(text=text, speaker=speaker, sample_rate=RATE, put_accent=True, put_yo=True)
    pcm = (audio.clamp(-1, 1) * 32767).to(torch.int16)
    with wave.open(os.path.join(OUT, key + ".wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(array("h", pcm.tolist()).tobytes())
    total += len(pcm) / RATE
print(f"{len(lines)} фраз, {total:.0f} с, диктор {speaker}")
