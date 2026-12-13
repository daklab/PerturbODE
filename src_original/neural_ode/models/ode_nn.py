import torch
import torch.nn as nn
import numpy as np
import os
from constants import *

if use_cuda == True:
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = "expandable_segments:True"


class ODE_nonlinear_sigmoid(nn.Module):

  def __init__(self, data_dim, latent_dim=200):
    super(ODE_nonlinear_sigmoid, self).__init__()

    self.B_1 = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(latent_dim, data_dim))))
    self.B_0 = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(data_dim,latent_dim))))
    self.W = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(1, data_dim))))
    self.f = torch.zeros(data_dim).to(device)
    self.intervention = torch.ones(data_dim).to(device)

    self.softplus = nn.Softplus()
    self.sigmoid = nn.Sigmoid()
    self.K = nn.Parameter(torch.randn(1, latent_dim, device=device) * 0.001)
    
  def forward(self, t, y):
    diag_intervention = torch.diagflat(self.intervention)
    W_non_negative = torch.relu(self.W)  
    diag_W = torch.diagflat(W_non_negative + 0.01)
    K_non_negative = self.softplus(self.K)

    return self.sigmoid(y @ self.B_0 - K_non_negative) @ self.B_1 @ diag_intervention  - y @ diag_W + self.f


class ODE_nonlinear_sigmoid_scale(nn.Module):

  def __init__(self, data_dim, latent_dim=200):
    super(ODE_nonlinear_sigmoid_scale, self).__init__()

    self.B_1 = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(latent_dim, data_dim))))
    self.B_0 = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(data_dim,latent_dim))))
    self.W = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(1, data_dim))))
    self.f = torch.zeros(data_dim).to(device)
    self.intervention = torch.ones(data_dim).to(device)

    self.softplus = nn.Softplus()
    self.sigmoid = nn.Sigmoid()
    self.K = nn.Parameter(torch.randn(1, latent_dim, device=device) * 0.001)
    self.sigmoid_scale = nn.Parameter(torch.randn(1, latent_dim, device=device) * 0.001)
    
  def forward(self, t, y):
    diag_intervention = torch.diagflat(self.intervention)
    W_non_negative = torch.relu(self.W)  
    diag_W = torch.diagflat(W_non_negative + 0.01)
    K_non_negative = self.softplus(self.K)

    return self.sigmoid( self.sigmoid_scale * (y @ self.B_0 - K_non_negative) ) @ self.B_1 @ diag_intervention  - y @ diag_W + self.f



class ODE_nonlinear_sigmoid_scale_variable_perturb(nn.Module):
  # Model version where 
  def __init__(self, data_dim, latent_dim=200):
    super(ODE_nonlinear_sigmoid_scale_variable_perturb, self).__init__()

    self.B_1 = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(latent_dim, data_dim))))
    self.B_0 = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(data_dim,latent_dim))))
    self.W = nn.Parameter(torch.tensor(np.random.normal(loc=0, scale=0.001, size=(1, data_dim))))
    self.perturb_strength = nn.Parameter(torch.ones(data_dim).to(device))

    self.intervention = torch.ones(data_dim).to(device)
    self.f = torch.zeros(data_dim).to(device)

    self.softplus = nn.Softplus()
    self.sigmoid = nn.Sigmoid()
    self.K = nn.Parameter(torch.randn(1, latent_dim, device=device) * 0.001)
    self.sigmoid_scale = nn.Parameter(torch.randn(1, latent_dim, device=device) * 0.001)
    
  def forward(self, t, y):
    diag_intervention = torch.diagflat(self.intervention)
    diag_perturb_eye = torch.diagflat(self.f)

    W_non_negative = torch.relu(self.W)  
    diag_W = torch.diagflat(W_non_negative + 0.01)
    K_non_negative = self.softplus(self.K)

    return self.sigmoid( self.sigmoid_scale * (y @ self.B_0 - K_non_negative) ) @ self.B_1 @ diag_intervention  - y @ diag_W + self.perturb_strength@diag_perturb_eye


