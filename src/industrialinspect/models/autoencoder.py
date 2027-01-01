
import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):

    def __init__(
        self,
        input_channels=3,
        latent_channels=64,
    ):

        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(

            nn.Conv2d(
                input_channels, 16,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                16, 32,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                32, 64,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                64, latent_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(
                latent_channels, 64,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                64, 32,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                32, 16,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                16, input_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.Sigmoid(),
        )

    def encode(self, x):

        return self.encoder(x)

    def decode(self, z):

        return self.decoder(z)

    def forward(self, x):

        z = self.encode(x)

        reconstruction = self.decode(z)

        return reconstruction
