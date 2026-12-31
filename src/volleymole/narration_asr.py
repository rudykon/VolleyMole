"""Frozen Chinese narration QA decoding and text normalization used in the local evaluation."""
import ctypes
import ctypes.util
import re
import subprocess

import numpy as np


PROMPT = '这是排球解说。十佳球，五大囧，网前，救球，起跳，队友，边线，回合。'
DIGITS = '零一二三四五六七八九'
UNITS = ('', '十', '百', '千')
TIME_NUMBER = re.compile(
    r'(?<![0-9.])(?P<ordinal>第)?(?P<number>[1-9][0-9]{0,3}|0)(?![0-9.])'
    r'(?P<unit>(?:多|余)?(?:年|月份|月|日|秒钟|秒|分钟|分|回合|次|场|局|球))?')


def spoken_form(text):
    def replace(match):
        ordinal, number, unit = match['ordinal'] or '', match['number'], match['unit'] or ''
        if not (ordinal or unit):
            return match.group()
        if unit == '年' and len(number) == 4:
            return ordinal + ''.join(DIGITS[int(char)] for char in number) + unit
        if int(number) == 0:
            return ordinal + DIGITS[0] + unit
        parts = []
        zero = False
        for pos, char in enumerate(number):
            digit = int(char)
            if not digit:
                zero = True
                continue
            if zero:
                parts.append(DIGITS[0])
                zero = False
            power = len(number) - pos - 1
            if (pos, power, digit) != (0, 1, 1):
                parts.append(DIGITS[digit])
            parts.append(UNITS[power])
        return ordinal + ''.join(parts) + unit
    return TIME_NUMBER.sub(replace, text)


def simplified(text):
    library = ctypes.CDLL(ctypes.util.find_library('opencc') or 'libopencc.so.1')
    library.opencc_open.argtypes = [ctypes.c_char_p]
    library.opencc_open.restype = ctypes.c_void_p
    library.opencc_close.argtypes = [ctypes.c_void_p]
    library.opencc_convert_utf8.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    library.opencc_convert_utf8.restype = ctypes.c_void_p
    library.opencc_convert_utf8_free.argtypes = [ctypes.c_void_p]
    handle = library.opencc_open(b't2s.json')
    if handle in (None, ctypes.c_void_p(-1).value):
        raise RuntimeError('OpenCC cannot open its t2s dictionary')
    try:
        encoded = text.encode()
        result = library.opencc_convert_utf8(handle, encoded, len(encoded))
        if not result:
            raise RuntimeError('OpenCC conversion failed')
        try:
            return ctypes.string_at(result).decode()
        finally:
            library.opencc_convert_utf8_free(result)
    finally:
        library.opencc_close(handle)


def transcribe(path, model_directory, device):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    # Bound decoding just beyond Whisper's QA window so long recordings are rejected.
    pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-t', '30.01',
                                   '-ar', '16000', '-ac', '1', '-f', 'f32le', '-'])
    samples = np.frombuffer(pcm, dtype='<f4').copy()
    if not 0 < len(samples) <= 30 * 16000:
        raise ValueError('Expected a nonempty narration clip of at most 30 seconds')
    dtype = torch.float16 if torch.device(device).type == 'cuda' else torch.float32
    processor = WhisperProcessor.from_pretrained(
        model_directory, local_files_only=True, language='zh', task='transcribe')
    processor.tokenizer.set_prefix_tokens(language='zh', task='transcribe', predict_timestamps=False)
    net = WhisperForConditionalGeneration.from_pretrained(
        model_directory, local_files_only=True, dtype=dtype).to(device).eval()
    features = processor([samples], sampling_rate=16000, return_tensors='pt', return_attention_mask=True)
    with torch.inference_mode():
        tokens = net.generate(input_features=features.input_features.to(device, dtype=dtype),
                              attention_mask=features.attention_mask.to(device), language='zh',
                              task='transcribe', prompt_ids=processor.get_prompt_ids(
                                  PROMPT, return_tensors='pt').to(device), max_new_tokens=128, num_beams=3)
    raw = processor.batch_decode(tokens, skip_special_tokens=True)[0]
    return {'raw': raw, 'text': spoken_form(simplified(raw))}
