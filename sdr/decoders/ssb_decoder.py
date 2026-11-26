import itertools
import math

from gnuradio import analog, blocks, filter, gr
from gnuradio.fft import window
from gnuradio.filter import firdes, pfb


class ssb_decoder(gr.top_block):
    def __init__(self, *, input, sample_rate, audio_rate, duration, output, sideband, carrier_offset):
        super().__init__("SSB decoder", catch_exceptions=True)

        # Translate the selected carrier to DC before extracting one sideband.
        low, high = (300, 3000) if sideband == "USB" else (-3000, -300)
        taps = firdes.complex_band_pass(1, sample_rate, low, high, 250, window.WIN_HAMMING)
        stages = [
            blocks.file_source(gr.sizeof_char, input, False),
            blocks.head(gr.sizeof_char, int(sample_rate * duration) * 2),
            blocks.add_const_bb(128),
            blocks.interleaved_char_to_complex(False, 1.0),
            blocks.rotator_cc(-math.tau * carrier_offset / sample_rate),
            filter.fir_filter_ccc(1, taps),
            analog.agc_cc(0.001, 0.35, 1.0, 20),
            blocks.complex_to_real(1),
            pfb.arb_resampler_fff(audio_rate / sample_rate, taps=None, flt_size=32, atten=100),
            output,
        ]
        for source, target in itertools.pairwise(stages):
            self.connect(source, target)
