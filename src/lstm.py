import torch
import torch.nn as nn
import pytorch_lightning as pl

class ActionClassificationLSTM(pl.LightningModule):
    def __init__(self, input_size, hidden_size, num_classes=6, learning_rate=0.001):
        super(ActionClassificationLSTM, self).__init__()
        self.save_hyperparameters()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.learning_rate = learning_rate

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = nn.functional.cross_entropy(y_hat, y)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = nn.functional.cross_entropy(y_hat, y)
        acc = (y_hat.argmax(dim=1) == y).float().mean()
        self.log('val_loss', loss)
        self.log('val_acc', acc)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)



class PoseDataModule(pl.LightningDataModule):
    def __init__(self, data_root, batch_size=512):
        super().__init__()
        self.data_root = data_root
        self.batch_size = batch_size

    def setup(self, stage=None):
        # Dummy setup
        pass

    def train_dataloader(self):
        # Dummy dataloader
        return torch.utils.data.DataLoader([], batch_size=self.batch_size)

    def val_dataloader(self):
        # Dummy dataloader
        return torch.utils.data.DataLoader([], batch_size=self.batch_size)
