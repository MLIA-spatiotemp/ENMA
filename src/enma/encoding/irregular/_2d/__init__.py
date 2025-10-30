"""2D irregular grid encoder components."""

from enma.encoding.irregular._2d.encoder_decoder import IrregularEncoderDecoder2D
from enma.encoding.irregular._2d.interpolator import Interpolator
from enma.encoding.irregular._2d.compressor import RegularEncoderDecoder2D as Compressor2D

__all__ = [
    "IrregularEncoderDecoder2D",
    "Interpolator",
    "Compressor2D",
]
