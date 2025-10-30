import torch

from enma.encoding.irregular._1d.encoder_decoder import IrregularEncoderDecoder1D
from enma.encoding.irregular._2d.encoder_decoder import IrregularEncoderDecoder2D
from enma.encoding.abstract import VarAutoEncoder
from enma.encoding.regular._1d.encoder_decoder import RegularEncoderDecoder1D
from enma.encoding.regular._2d.encoder_decoder import RegularEncoderDecoder2D
from enma.process.model import ENMA


AE_MODELS = {
    "irregular-1d": IrregularEncoderDecoder1D,
    "irregular-2d": IrregularEncoderDecoder2D,
    "regular-1d": RegularEncoderDecoder1D,
    "regular-2d": RegularEncoderDecoder2D,
}


def init_ae_model(tmp):
    try:
        ae_impl = AE_MODELS[tmp["cfg"].model.name]
    except KeyError as exc:
        raise NotImplementedError(f"Model {tmp['cfg'].model.name} not implemented.") from exc

    ae_model = VarAutoEncoder(tmp["cfg"], ae_impl(tmp["cfg"]))
    state_dict = tmp["model"]

    first_key = next(iter(state_dict))
    if first_key.startswith("module.module."):
        prefix = "module.module."
        state_dict = {k[len(prefix) :]: v for k, v in state_dict.items()}
    elif first_key.startswith("module."):
        prefix = "module."
        state_dict = {k[len(prefix) :]: v for k, v in state_dict.items()}

    ae_model.load_state_dict(state_dict)
    for param in ae_model.parameters():
        param.requires_grad = False
    return ae_model


def build_model(cfg, tmp):
    modules = {"vae": init_ae_model(tmp)}
    if cfg.model.name == "enma":
        modules["model"] = ENMA(cfg)

    if not cfg.cuda.cpu:
        for module in modules.values():
            module.cuda()

    if cfg.cuda.compile:
        for name, module in modules.items():
            modules[name] = torch.compile(module)

    return modules
