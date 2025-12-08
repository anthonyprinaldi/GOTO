import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim
from data import testing_examples, training_examples, training_examples_scaled
from network import ExampleNetwork
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

os.makedirs("FourDigits/frames", exist_ok=True)

#### CONFIG ####
HIDDEN_DIM = 3
LR=5e-3
EPOCHS = 300
BATCH_SIZE = 8
SCALED_DATA = False
#### END CONFIG ####

fig = plt.figure(figsize=(12, 8))
gs = fig.add_gridspec(2, 2)
ax_w1 = fig.add_subplot(gs[0, 0])
ax_w2 = fig.add_subplot(gs[0, 1])
ax_text = fig.add_subplot(gs[1, :])
plt.ion()
plt.show(block=False)

img1 = None
img2 = None
colorbar = None
text_cells_1 = []
text_cells_2 = []
text_box = None

def plot_weights(model, epoch, val):
    global img1, img2, colorbar, text_cells_1, text_cells_2, text_box
    
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]

    val_in_np = val[0].detach().cpu().numpy()
    val_out_np = val[1].detach().cpu().numpy().reshape(-1)
    txt = (
        f"Validation Input (4D array):\n{val_in_np}\n\n"
        f"Model Output (4D array):\n{
            [f'{x:.2f}' for x in val_out_np.tolist()]
        }"
    )

    w1 = layers[0].weight.detach().cpu().numpy()
    w2 = layers[1].weight.detach().cpu().numpy()

    vmin = -1.
    vmax = 1.

    if img1 is None:
        img1 = ax_w1.imshow(w1, cmap="viridis", vmin=vmin, vmax=vmax)
        ax_w1.set_title(f"Layer 1 Weights (Epoch {epoch})")
        ax_w1.set_xlabel("Input Features")
        ax_w1.set_ylabel("Output Units")

        img2 = ax_w2.imshow(w2, cmap="viridis", vmin=vmin, vmax=vmax)
        ax_w2.set_title(f"Layer 2 Weights (Epoch {epoch})")
        ax_w2.set_xlabel("Input Features")
        ax_w2.set_ylabel("Output Units")

        colorbar = fig.colorbar(img1, ax=[ax_w1,ax_w2], location="right", shrink=0.85)
        colorbar.set_label("Weight Value")

        for i in range(w1.shape[0]):
            row = []
            for j in range(w1.shape[1]):
                t = ax_w1.text(j, i, f"{w1[i,j]:.2f}", ha="center", va="center", color="white")
                row.append(t)
            text_cells_1.append(row)

        for i in range(w2.shape[0]):
            row = []
            for j in range(w2.shape[1]):
                t = ax_w2.text(j, i, f"{w2[i,j]:.2f}", ha="center", va="center", color="white")
                row.append(t)
            text_cells_2.append(row)
        
        ax_text.set_axis_off()
        text_box = ax_text.text(
            0.01, 0.95, txt, va="top", ha="left", fontsize=10, family="monospace"
        )

    else:
        img1.set_data(w1)
        img1.set_clim(vmin, vmax)
        ax_w1.set_title(f"Layer 1 Weights (Epoch {epoch})")

        img2.set_data(w2)
        img2.set_clim(vmin, vmax)
        ax_w2.set_title(f"Layer 2 Weights (Epoch {epoch})")

        for i in range(w1.shape[0]):
            for j in range(w1.shape[1]):
                text_cells_1[i][j].set_text(f"{w1[i,j]:.2f}")

        for i in range(w2.shape[0]):
            for j in range(w2.shape[1]):
                text_cells_2[i][j].set_text(f"{w2[i,j]:.2f}")

        colorbar.update_normal(img1)
        text_box.set_text(txt)

    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.01)


train = training_examples if SCALED_DATA is False else training_examples_scaled
train_dataset = TensorDataset(torch.from_numpy(train).to(dtype=torch.float32))
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

val_dataset = TensorDataset(torch.from_numpy(testing_examples).to(dtype=torch.float32))
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

if __name__ == '__main__':
    model = ExampleNetwork(hidden_dim=HIDDEN_DIM)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in tqdm(range(EPOCHS)):
        total_loss = 0.0

        for batch in train_loader:
            batch = batch[0]
            optimizer.zero_grad()
            target = batch.clone()
            preds = model(batch)
            loss = criterion(preds, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
    
        tqdm.write(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss:.4f}")
        # validation step
        with torch.no_grad():
            for batch in val_loader:
                batch = batch[0]
                target=batch.clone()
                preds=model(batch)
                break
        plot_weights(model, epoch, (target, preds))
        fig.savefig(f"FourDigits/frames/frame_{epoch:04d}.png")