"""Decode source speech locally, pass only recognized text to the fixed voice."""
import argparse
import json
import wave
from pathlib import Path

from faster_whisper import WhisperModel
from piper import PiperVoice, SynthesisConfig
from fetch import MODELS


class TextReader:
    def __init__(self):
        self.recognizer = WhisperModel(str(MODELS/'whisper'), device='cpu',
                                       compute_type='int8', cpu_threads=4, local_files_only=True)
        self.voice = PiperVoice.load(MODELS/'piper/en_US-lessac-medium.onnx')

    def convert(self, audio, output):
        segments, _ = self.recognizer.transcribe(str(audio), language='en', beam_size=5,
                                                 condition_on_previous_text=False, vad_filter=False)
        text = ' '.join(s.text.strip() for s in segments).strip()
        if not text:
            raise ValueError('Source recognizer returned empty text')
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix('.partial.wav')
        with wave.open(str(tmp), 'wb') as wav:
            self.voice.synthesize_wav(text, wav, syn_config=SynthesisConfig(
                length_scale=1.0, noise_scale=0.0, noise_w_scale=0.0))
        tmp.replace(output)
        return text


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('audio', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps({'transcript': TextReader().convert(args.audio, args.output)}))
