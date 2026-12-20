import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv, BatchNorm

# Graph Encoder
class GraphEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()

        self.conv1 = GATConv(input_dim, 512, heads=2, dropout=0.2)
        self.bn1 = BatchNorm(512 * 2)
        self.drop1 = nn.Dropout(0.2)

        self.conv2 = GATConv(512 * 2, 256, heads=2, dropout=0.2)
        self.bn2 = BatchNorm(256 * 2)
        self.drop2 = nn.Dropout(0.15)

        self.conv3 = GATConv(256 * 2, 128, heads=1, dropout=0.1)
        self.bn3 = BatchNorm(128)
        self.drop3 = nn.Dropout(0.1)

        self.conv4 = GATConv(128, 64, heads=1, dropout=0.1)
        self.bn4 = BatchNorm(64)

        self.fc = nn.Linear(64, latent_dim)
        self.bn5 = nn.BatchNorm1d(latent_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = self.drop1(x)

        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = self.drop2(x)

        x = F.relu(self.bn3(self.conv3(x, edge_index)))
        x = self.drop3(x)

        x = F.relu(self.bn4(self.conv4(x, edge_index)))
        x = self.fc(x)
        x = self.bn5(x)
        return x


# Graph Decoder
class GraphDecoder(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super().__init__()

        self.fc1 = nn.Linear(latent_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.drop1 = nn.Dropout(0.1)

        self.fc2 = nn.Linear(64, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.drop2 = nn.Dropout(0.1)

        self.fc3 = nn.Linear(128, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.drop3 = nn.Dropout(0.15)

        self.fc4 = nn.Linear(256, output_dim)

    def forward(self, z):
        z = F.relu(self.bn1(self.fc1(z)))
        z = self.drop1(z)

        z = F.relu(self.bn2(self.fc2(z)))
        z = self.drop2(z)

        z = F.relu(self.bn3(self.fc3(z)))
        z = self.drop3(z)

        return self.fc4(z)

# Graph AutoEncoder
class GraphAutoEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = GraphEncoder(input_dim, latent_dim)
        self.decoder = GraphDecoder(latent_dim, input_dim)

    def forward(self, data):
        z = self.encoder(data.x, data.edge_index)
        recon_x = self.decoder(z)
        return z, recon_x

    def loss_function(self, x, recon_x):
        return F.mse_loss(recon_x, x, reduction="mean")