"""1D irregular grid encoder components."""

from enma.encoding.irregular._1d.encoder_decoder import IrregularEncoderDecoder1D
from enma.encoding.irregular._1d.interpolator import Interpolator
from enma.encoding.irregular._1d.compressor import RegularEncoderDecoder1D as Compressor1D

__all__ = [
    "IrregularEncoderDecoder1D",
    "Interpolator",
    "Compressor1D",
]
