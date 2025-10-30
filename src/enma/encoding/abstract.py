import torch
import torch.nn as nn
import einops

from enma.utils.distributions import DiagonalGaussianDistribution


class AutoEncoder(nn.Module):
    """
    Base class for autoencoder architectures in ENMA.

    Provides a common interface for encoding PDE solutions to latent space
    and decoding them back. This class serves as a wrapper around specific
    encoder implementations.

    Args:
        cfg: Configuration object with model hyperparameters
        model: Optional encoder model instance to wrap
    """
    def __init__(self, cfg, model=None):
        super(AutoEncoder, self).__init__()
        self.cfg = cfg
        if model is not None:
            self.model = model

    def forward(self, states, coords, new_coords=None):
        if new_coords==None:
            new_coords = coords 
        z = self.encode(states, coords)
        return self.decode(z, new_coords)

    def encode(self, states, coords):
        return self.model.encode(states, coords)

    def decode(self, latent, query_coords):
        return self.model.decode(latent, query_coords)

    def set_model(self, model):
        self.model = model

class VarAutoEncoder(nn.Module):
    """
    Variational Autoencoder wrapper for PDE solution encoding.

    Extends a base autoencoder with variational inference capabilities,
    learning a probabilistic latent representation using reparameterization trick.

    Args:
        cfg: Configuration object with model hyperparameters
        model: Base encoder model to add variational layers to
    """
    def __init__(self, cfg, model):
        super(VarAutoEncoder, self).__init__()

        self.cfg = cfg
        if model is not None:
            self.model = model

        self.mean_fc = nn.Sequential(nn.Linear(self.model.token_dim, self.model.token_dim))
        self.logvar_fc = nn.Sequential(nn.Linear(self.model.token_dim, self.model.token_dim))
        self.sample_posterior = 1
         
    def forward(self, states, coords, new_coords=None):
        if new_coords==None:
            new_coords = coords

        x = self.model.encode(states, coords) # B, num_token, token_dim

        mu=self.mean_fc(x) # B, num_token*token_dim
        log_var = self.logvar_fc(x) # B, num_token*token_dim
        posterior = DiagonalGaussianDistribution(mu, log_var)

        if self.sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode() # B, num_token, token_dim
        x = self.model.decode(z, new_coords)

        kl_loss = posterior.kl()
        kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]
        
        return x, kl_loss

    def encode(self, states, coords):
        return self.model.encode(states, coords)

    def decode(self, latent, coords):
        mu=self.mean_fc(latent) # B, num_token*token_dim
        log_var = self.logvar_fc(latent) # B, num_token*token_dim
        posterior = DiagonalGaussianDistribution(mu, log_var)

        if self.sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode() # B, num_token, token_dim
        return self.model.decode(z, coords)

    def set_model(self, model):
        self.model = model