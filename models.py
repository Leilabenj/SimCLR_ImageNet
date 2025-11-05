import torch.nn as nn
from torchvision.models import resnet18, resnet34
import torch.nn.functional as F
import torchvision.transforms as T
import sys


# ImageNet normalization
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

########### Transforms ############
default_transform_new = T.Compose([
    T.ToPILImage(),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), 
])

main_mod = sys.modules.get('__main__')
if main_mod and hasattr(main_mod, 'default_transform'):
    main_mod.default_transform = default_transform_new


class ImageEncoder(nn.Module):
    """
    A simple neural network template for self-supervised learning.

    Structure:
    1. Encoder: Maps an input image of shape 
       (input_channels, input_dim, input_dim) 
       into a lower-dimensional feature representation.
    2. Projector: Transforms the encoder output into the final 
       embedding space of size `proj_dim`.

    Notes:
    - DO NOT modify the fixed class variables: 
      `input_dim`, `input_channels`, and `feature_dim`.
    - You may freely modify the architecture of the encoder 
      and projector (layers, activations, normalization, etc.).
    - You may add additional helper functions or class variables if needed.
    """

    ####### DO NOT MODIFY THE CLASS VARIABLES #######
    input_dim: int = 64
    input_channels: int = 3
    feature_dim: int = 1000
    proj_dim: int = 128
    #################################################

    def __init__(self):
        super().__init__()


        ######################## TODO: YOUR CODE HERE ########################
        # Define the layers of the encoder and projector here

        # Encoder: flattens the image and learns a compact feature representation
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.input_channels * self.input_dim * self.input_dim, self.feature_dim),
            nn.ReLU(),
        )

        # Projector: maps encoder features into the final embedding space
        self.projector = nn.Linear(self.feature_dim, self.proj_dim)
        
        ######################################################################

    def forward(self, x):
        """
        Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor of shape 
                              (batch_size, input_channels, input_dim, input_dim).

        Returns:
            torch.Tensor: Output embedding of shape (batch_size, proj_dim).
        """
        features = self.encoder(x)   # (batch_size, ...)
        projected_features = self.projector(features)  # (batch_size, proj_dim)
        return features, projected_features
    
    def get_features(self, x):
        """
        Get the features from the encoder.

        Args:
            x (torch.Tensor): Input tensor of shape 
                              (batch_size, input_channels, input_dim, input_dim).

        Returns:
            torch.Tensor: Output features of shape (batch_size, feature_dim).
        """
        features = self.encoder(x)
        features = F.normalize(features, dim=1)
        return features


class SimCLRBaseline(nn.Module):
    """
    A simple neural network template for self-supervised learning.

    Structure:
    1. Encoder: Maps an input image of shape 
       (input_channels, input_dim, input_dim) 
       into a lower-dimensional feature representation.
    2. Projector: Transforms the encoder output into the final 
       embedding space of size `proj_dim`.

    Notes:
    - DO NOT modify the fixed class variables: 
      `input_dim`, `input_channels`, and `feature_dim`.
    - You may freely modify the architecture of the encoder 
      and projector (layers, activations, normalization, etc.).
    - You may add additional helper functions or class variables if needed.
    """

    ####### DO NOT MODIFY THE CLASS VARIABLES #######
    input_dim: int = 64
    input_channels: int = 3
    feature_dim: int = 1000
    proj_dim: int = 128
    #################################################

    def __init__(self, proj_dim=128, hidden=2048, features_dim=1000):
        super().__init__()


        ######################## TODO: YOUR CODE HERE ########################
        # Define the layers of the encoder and projector here

        # Encoder: flattens the image and learns a compact feature representation
        enc = resnet18(weights=None)
        enc.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        enc.maxpool = nn.Identity()
        # Make encoder output 1000-d features
        enc.fc = nn.Linear(512, features_dim, bias=True)
        self.encoder = enc

        # Projector: maps encoder features into the final embedding space
        self.projector = nn.Sequential(
            nn.Linear(features_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, proj_dim) # (bs, proj_dim)
        )
        
        ######################################################################

    def normalize(self, x, eps=1e-8):
        """
        Normalizes a batch of feature vectors.
        """
        return x / (x.norm(dim=-1, keepdim=True) + eps)

    def forward(self, x):
        """
        x: (batch_size, channels, height, width) tensor of images
        returns: repr (batch_size, feature_dim), proj (batch_size, proj_dim)
        """
        # TODO
        repr = self.encoder(x)
        proj = self.normalize(self.projector(repr))
        return repr, proj
    
    def get_features(self, x):
        """
        Get the features from the encoder.

        Args:
            x (torch.Tensor): Input tensor of shape 
                              (batch_size, input_channels, input_dim, input_dim).

        Returns:
            torch.Tensor: Output features of shape (batch_size, feature_dim).
        """
        features = self.encoder(x)
        features = F.normalize(features, dim=1)
        return features


class SimCLRResnet34(nn.Module):
    """
    A simple neural network template for self-supervised learning.

    Structure:
    1. Encoder: Maps an input image of shape 
       (input_channels, input_dim, input_dim) 
       into a lower-dimensional feature representation.
    2. Projector: Transforms the encoder output into the final 
       embedding space of size `proj_dim`.

    Notes:
    - DO NOT modify the fixed class variables: 
      `input_dim`, `input_channels`, and `feature_dim`.
    - You may freely modify the architecture of the encoder 
      and projector (layers, activations, normalization, etc.).
    - You may add additional helper functions or class variables if needed.
    """

    ####### DO NOT MODIFY THE CLASS VARIABLES #######
    input_dim: int = 64
    input_channels: int = 3
    feature_dim: int = 1000
    proj_dim: int = 128
    #################################################

    def __init__(self, proj_dim=128, hidden=2048):
        super().__init__()


        ######################## TODO: YOUR CODE HERE ########################
        # Define the layers of the encoder and projector here

        # Encoder: flattens the image and learns a compact feature representation
        enc = resnet34(weights=None)
        # 3x3 stem, stride=1, padding=1; remove maxpool (keeps spatial detail at 64x64)
        enc.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        enc.maxpool = nn.Identity()
        # Keep global average pooling; map to 1000-d features as required
        enc.fc = nn.Linear(512, self.feature_dim, bias=True)
        self.encoder = enc

        # Projector: maps encoder features into the final embedding space
        #1000 -> 2048 -> 2048 -> proj_dim 
        self.projector = nn.Sequential(
            nn.Linear(self.feature_dim, hidden, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),

            nn.Linear(hidden, hidden, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),

            nn.Linear(hidden, proj_dim, bias=True),  # no BN here
        )

        self._init_weights()
        
        ######################################################################

    def _init_weights(self):
        for m in self.projector.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Initialize the final encoder fc gently (helps early training stability)
        if isinstance(self.encoder.fc, nn.Linear):
            nn.init.trunc_normal_(self.encoder.fc.weight, std=0.02)
            if self.encoder.fc.bias is not None:
                nn.init.zeros_(self.encoder.fc.bias)

    def normalize(self, x, eps=1e-8):
        """
        Normalizes a batch of feature vectors.
        """
        return x / (x.norm(dim=-1, keepdim=True) + eps)

    def forward(self, x):
        """
        Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor of shape 
                              (batch_size, input_channels, input_dim, input_dim).

        Returns:
            torch.Tensor: Output embedding of shape (batch_size, proj_dim).
        """
        features = self.encoder(x)   # (batch_size, ...)
        projected_features = self.projector(features)
        projected_features_norm = self.normalize(projected_features)  # (batch_size, proj_dim)
        return features, projected_features_norm
    
    def get_features(self, x):
        """
        Get the features from the encoder.

        Args:
            x (torch.Tensor): Input tensor of shape 
                              (batch_size, input_channels, input_dim, input_dim).

        Returns:
            torch.Tensor: Output features of shape (batch_size, feature_dim).
        """
        features = self.encoder(x)
        features = F.normalize(features, dim=1)
        return features


