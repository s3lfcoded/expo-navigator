"""Пробы голосов Silero: одна и та же фраза разными дикторами."""
import os, wave, warnings
from array import array
warnings.filterwarnings("ignore")
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "v4_ru.pt")
if not os.path.exists(MODEL):
    torch.hub.download_url_to_file("https://models.silero.ai/models/tts/ru/v4_ru.pt", MODEL)

model = torch.package.PackageImporter(MODEL).load_pickle("tts_models", "model")
model.to(torch.device("cpu"))

TEXT = ("Маршрут: вход, холл, лифт, сцена. Всего шесть минут. "
        "Шаг первый. Прямо от дверей, через турникеты. Две минуты.")
OUT = os.path.join(HERE, "..", "voice-samples")
os.makedirs(OUT, exist_ok=True)
RATE = 48000

for speaker in ["xenia", "baya", "kseniya", "aidar", "eugene"]:
    audio = model.apply_tts(text=TEXT, speaker=speaker, sample_rate=RATE, put_accent=True, put_yo=True)
    pcm = (audio.clamp(-1, 1) * 32767).to(torch.int16)
    with wave.open(os.path.join(OUT, speaker + ".wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(array("h", pcm.tolist()).tobytes())
    print(speaker, round(len(pcm) / RATE, 1), "s")
