"""Detect squelch signaling in unsigned 8-bit interleaved FM I/Q recordings."""

from collections import Counter

import numpy as np


# ETSI TS 103 236 CTCSS frequencies plus commonly supported radio tones.
CTCSS_TONES = np.array([
    67.0, 69.3, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8,
    97.4, 100.0, 103.5, 107.2, 110.9, 114.8, 118.8, 123.0, 127.3, 131.8,
    136.5, 141.3, 146.2, 151.4, 156.7, 159.8, 162.2, 165.5, 167.9, 171.3,
    173.8, 177.3, 179.9, 183.5, 186.2, 189.9, 192.8, 196.6, 199.5, 203.5,
    206.5, 210.7, 218.1, 225.7, 229.1, 233.6, 241.8, 250.3, 254.1,
])
DCS_CODES = """
023 025 026 031 032 036 043 047 051 053 054 065 071 072 073 074
114 115 116 122 125 131 132 134 143 145 152 155 156 162 165 172 174
205 212 223 225 226 243 244 245 246 251 252 255 261 263 265 266 271 274
306 311 315 325 331 332 343 346 351 356 364 365 371
411 412 413 423 431 432 445 446 452 454 455 462 464 465 466
503 506 516 523 526 532 546 565 606 612 624 627 631 632 645 654
662 664 703 712 723 731 732 734 743 754
""".split()
DCS_BITS = 23
DCS_RATE = 134.4
DCS_MASK = (1 << DCS_BITS) - 1


def dcs_word(code):
    # The nine octal code bits follow a fixed 100 prefix. The remaining
    # eleven bits are a systematic cyclic Golay check, transmitted LSB first.
    data = 0x800 | int(code, 8)
    remainder = data << 11
    for bit in range(22, 10, -1):
        if remainder & (1 << bit):
            remainder ^= 0xC75 << (bit - 11)
    return (remainder << 12) | data


DCS_WORDS = {
    pattern: f"{code}{polarity}"
    for code in DCS_CODES
    for pattern, polarity in ((dcs_word(code), "N"), (dcs_word(code) ^ DCS_MASK, "I"))
}


def detect_dcs(audio, rate):
    # Keep the slow NRZ waveform while removing FM tuning offset and speech.
    spectrum = np.fft.rfft(audio)
    frequencies = np.fft.rfftfreq(len(audio), 1 / rate)
    spectrum[(frequencies < 5) | (frequencies > 180)] = 0
    baseband = np.fft.irfft(spectrum, n=len(audio))
    bit_width = rate / DCS_RATE
    sample_positions = np.arange(len(baseband))
    matches = set()
    for phase in np.linspace(0, bit_width, 16, endpoint=False):
        centers = np.arange(phase, len(baseband) - bit_width / 4, bit_width)
        samples = sum(np.interp(centers + bit_width * offset, sample_positions, baseband)
                      for offset in (-0.2, 0, 0.2))
        word = 0
        last = {}
        for index, bit in enumerate(samples > 0):
            word = (word >> 1) | (int(bit) << (DCS_BITS - 1))
            if index < DCS_BITS - 1 or word not in DCS_WORDS:
                continue
            previous, run = last.get(word, (-DCS_BITS - 1, 0))
            run = run + 1 if index - previous == DCS_BITS else 1
            if run >= 3:
                matches.add(DCS_WORDS[word])
            last[word] = index, run
    return sorted(matches)


def detect_ctcss(audio, rate):
    window_size = int(rate * 0.75)
    fft_size = 8 * window_size
    window = np.hanning(window_size)
    frequencies = np.fft.rfftfreq(fft_size, 1 / rate)
    band = (frequencies >= 60) & (frequencies <= 270)
    candidates = []
    for start in range(0, len(audio) - window_size + 1, window_size):
        segment = audio[start:start + window_size]
        power = np.abs(np.fft.rfft((segment - segment.mean()) * window, fft_size)) ** 2
        search = power[band]
        peak = search.argmax()
        frequency = frequencies[band][peak]
        tone = CTCSS_TONES[np.abs(CTCSS_TONES - frequency).argmin()]
        if abs(tone - frequency) <= 0.8 and search[peak] > max(16 * np.median(search), 0):
            candidates.append(tone)
    if candidates:
        tone, count = Counter(candidates).most_common(1)[0]
        if count >= 2 and count > len(audio) // window_size / 2:
            return float(tone)
    return None


def detect_privacy_tone(path, sample_rate):
    """Analyze up to five seconds, leaving the recording file untouched."""
    if not 2_000 <= sample_rate <= 250_000:
        return None
    with open(path, "rb") as recording:
        data = np.fromfile(recording, dtype=np.uint8, count=sample_rate * 10)
    if data.size < sample_rate * 3:
        return None
    iq = data[:data.size // 2 * 2].astype(np.float32).reshape(-1, 2) - 127.5
    samples = iq[:, 0] + 1j * iq[:, 1]
    audio = np.angle(samples[1:] * samples[:-1].conj())
    decimation = sample_rate // 2000
    audio = audio[:len(audio) // decimation * decimation].reshape(-1, decimation).mean(axis=1)
    rate = sample_rate / decimation
    codes = detect_dcs(audio, rate)
    if codes:
        return "DCS " + " / ".join(codes)
    tone = detect_ctcss(audio, rate)
    return f"CTCSS {tone:.1f} Hz" if tone is not None else None
