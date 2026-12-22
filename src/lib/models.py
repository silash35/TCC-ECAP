import copy
from typing import TypedDict

import torch
from torch import nn

from .utils import denormalize, mean_square, normalize, notify_training_end


class DataInfo(TypedDict):
    in_min: torch.Tensor
    in_max: torch.Tensor
    out_min: torch.Tensor
    out_max: torch.Tensor


class BaseModel(nn.Module):
    def loss_fn(self, Y_pred, Y_true, params=None):
        return mean_square(Y_pred - Y_true), None

    def _fit(self, X_train, Y_train, optimizer):
        self.train()
        Y_pred = self(X_train)
        train_loss, _ = self.loss_fn(Y_pred, Y_train)

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        return train_loss

    def fit(self, X_train, Y_train, optimizer, epochs: int):
        history = []

        best_loss = torch.tensor(float("inf"))
        best_state_dict = None
        best_epoch = -1

        for epoch in range(epochs):
            train_loss = self._fit(X_train, Y_train, optimizer)

            # record history
            history.append(train_loss.item())

            # save best model
            if train_loss < best_loss:
                best_loss = train_loss
                best_state_dict = copy.deepcopy(self.state_dict())
                best_epoch = epoch

            # print progress
            if epoch % 500 == 0:
                print(f"Epoch {epoch:5d} | train_loss={train_loss.item():.6f}")

        print("Final Training Loss:", history[-1])
        print("Best Training Loss:", best_loss.item(), "at epoch", best_epoch)

        # load best model
        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)

        notify_training_end()

        return history, best_epoch


class FNN(BaseModel):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        dataInfo: DataInfo | None = None,
    ):
        super().__init__()
        self.hidden_layer = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_size),
        )

        if dataInfo is not None:
            self.in_min = dataInfo["in_min"]
            self.in_max = dataInfo["in_max"]
            self.out_min = dataInfo["out_min"]
            self.out_max = dataInfo["out_max"]
        else:
            self.in_min = -torch.ones(input_size)
            self.in_max = torch.ones(input_size)
            self.out_min = -torch.ones(output_size)
            self.out_max = torch.ones(output_size)

    def forward(self, x, disable_norm: bool = False):
        if disable_norm:
            return self.hidden_layer(x)

        return denormalize(
            self.hidden_layer(normalize(x, self.in_min, self.in_max)),
            self.out_min,
            self.out_max,
        )
