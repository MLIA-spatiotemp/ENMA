from enma.encoding.abstract import VarAutoEncoder
from enma.encoding.trainer import TrainerIrregular

from enma.encoding.irregular._1d.encoder_decoder import IrregularEncoderDecoder1D
from enma.encoding.irregular._2d.encoder_decoder import IrregularEncoderDecoder2D

from enma.encoding.regular._1d.encoder_decoder import RegularEncoderDecoder1D
from enma.encoding.regular._2d.encoder_decoder import RegularEncoderDecoder2D

from enma.utils import to_cuda

models={
        'irregular-1d': IrregularEncoderDecoder1D,
        "irregular-2d": IrregularEncoderDecoder2D,
        'regular-1d': RegularEncoderDecoder1D,
        'regular-2d': RegularEncoderDecoder2D,
        }

def init_model(name, cfg):
    try:
        return {'model': to_cuda(VarAutoEncoder(cfg, models[name](cfg)))}
    except KeyError :
        raise NotImplementedError(f'Model {name} not implemented.')

trainers={
    "vae": TrainerIrregular,
        }

def init_training(name, modules, model_dir, cfg, checkpoint):
    try:
        tr = trainers[name](modules, cfg, model_dir, checkpoint)
        return tr
    except KeyError : 
        raise NotImplementedError(f'Training {name} not implemented.')