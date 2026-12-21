import sys
import numpy as np
import torch
import torch.nn as nn
import os
from torch.utils.data import DataLoader

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Joint"))
from experiment_protocol import calibration_splits
from model import ConvertNet
from train import RealToSimDataset


def test():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_path = os.path.join("ConvertNet/models", "best_u.pth")
    model = ConvertNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    os.makedirs("ConvertNet/result", exist_ok=True)
    full_dataset = RealToSimDataset()
    _, _, test_dataset = calibration_splits(full_dataset)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False)
    mse_list = []
    for idx, (real_tensor, sim_tensor) in enumerate(test_loader):
        real_tensor = real_tensor.to(device)
        sim_tensor = sim_tensor.to(device)
        with torch.no_grad():
            pred_tensor = model(real_tensor)
        mse = nn.MSELoss()(pred_tensor, sim_tensor).item()
        mse_list.append(mse)

        if idx % 40 == 0:
            print(f"Sample {idx}: MSE = {mse:.6f}")

    overall_mse = np.mean(mse_list)
    print(f"Test Mean MSE(Test Loss) = {overall_mse:.6f}")

    with open(os.path.join("ConvertNet/result", "real2sim_mse.txt"), "w") as f:
        f.write(f"Test sample size: {len(mse_list)}\n")
        f.write(f"Test Mean MSE: {overall_mse:.6f}\n")
        f.write("\nTest sample MSE:\n")
        for i, mse in enumerate(mse_list):
            f.write(f"Sample {i}: {mse:.6f}\n")
    return overall_mse


if __name__ == "__main__":
    test_mse = test()

# tensorboard --logdir=ConvertNet/logs_u --port=6006