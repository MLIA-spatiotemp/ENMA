"""
ENMA Encoding Module

Variational autoencoder implementations for compressing PDE solutions.
"""

from enma.encoding.abstract import AutoEncoder, VarAutoEncoder
from enma.encoding.trainer import TrainerIrregular
from enma.encoding.irregular._1d.encoder_decoder import IrregularEncoderDecoder1D
from enma.encoding.irregular._2d.encoder_decoder import IrregularEncoderDecoder2D
from enma.encoding.regular._1d.encoder_decoder import RegularEncoderDecoder1D
from enma.encoding.regular._2d.encoder_decoder import RegularEncoderDecoder2D

__all__ = [
    "AutoEncoder",
    "VarAutoEncoder",
    "TrainerIrregular",
    "IrregularEncoderDecoder1D",
    "IrregularEncoderDecoder2D",
    "RegularEncoderDecoder1D",
    "RegularEncoderDecoder2D",
]
