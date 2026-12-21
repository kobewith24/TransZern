import numpy as np
import torch.nn as nn
import torch
from model import ZernikeNet
from dataset import PreGeneratedDataset
import os
from torch.utils.data import DataLoader, Subset
from zernike import zernike_phase_from_coeffs
from propagation import angular_spectrum_propagation
from lg_vortex import generate_vortex_beam


def test():
    num_modes = 15
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载PINN训练后的模型
    model_path = os.path.join("ZernikeNet/models", "best_z.pth")
    model = ZernikeNet(num_modes=num_modes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    # 用测试集中的仿真样本进行测试 (索引9000 - 10000)
    full_dataset = PreGeneratedDataset(dataset_dir="ZernikeNet/datasets", device=device)
    test_dataset = Subset(full_dataset, range(9000, 10000))
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False)
    
    mse_list = []
    
    os.makedirs('ZernikeNet/result', exist_ok=True)

    coeffs_file_path = os.path.join('ZernikeNet/result', 'coeffs_simulated.txt')
    with open(coeffs_file_path, 'w') as f:
        f.write("{:<8}\t{:<15}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\n".format(
            "Sample", "Type", "MSE", "Z0", "Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8", "Z9", "Z10", "Z11", "Z12", "Z13", "Z14"))
    
    # PINN损失函数用于测试
    class TestPhysicalInformedLoss(nn.Module):
        def __init__(self, coeff_weight=1.0, intensity_weight=0.3, epsilon=1e-8):
            super().__init__()
            self.coeff_weight = coeff_weight
            self.intensity_weight = intensity_weight
            self.epsilon = epsilon
            self.register_buffer('ranges', torch.tensor([
                15.0, 15.0, 12.0, 12.0, 12.0,
                9.0, 9.0, 9.0, 9.0,
                6.0, 6.0, 6.0, 6.0, 6.0
            ]))
            
        def forward(self, coeffs_pred, coeffs_true, I_distorted, device):
            ranges = self.ranges.to(coeffs_pred.device)
            pred_norm = coeffs_pred[:, 1:15] / ranges
            true_norm = coeffs_true[:, 1:15] / ranges
            coeff_loss = nn.MSELoss()(pred_norm, true_norm)
            intensity_loss = self.compute_intensity_consistency_loss(
                coeffs_pred, coeffs_true, I_distorted, device
            )
            total_loss = (self.coeff_weight * coeff_loss + self.intensity_weight * intensity_loss)
            return total_loss
        
        def compute_intensity_consistency_loss(self, coeffs_pred, coeffs_true, I_distorted, device):
            batch_size = coeffs_pred.size(0)
            intensity_losses = []
            
            grid_size = 400
            l = int(os.environ.get("TRANSZERN_CHARGE", "20"))
            L = 6e-3
            w = 2e-3
            wavelength = 532e-9
            z = 300e-3
            
            for i in range(batch_size):
                E0 = generate_vortex_beam(grid_size, l, L, w, device=device)
                phi_aberr_true = zernike_phase_from_coeffs(
                    coeffs_true[i], grid_size=grid_size, device=device
                )
                E_aberr = E0 * torch.exp(1j * phi_aberr_true)
                phi_correct_pred = zernike_phase_from_coeffs(
                    coeffs_pred[i], grid_size=grid_size, device=device
                )
                E_corrected = E_aberr * torch.exp(-1j * phi_correct_pred)
                U_corrected = angular_spectrum_propagation(
                    E_corrected, wavelength=wavelength, z=z, L=L, device=device
                )
                I_corrected_pred = torch.abs(U_corrected) ** 2
                
                U_ideal = angular_spectrum_propagation(
                    E0, wavelength=wavelength, z=z, L=L, device=device
                )
                I_ideal = torch.abs(U_ideal) ** 2
                
                I_pred_norm = (I_corrected_pred - I_corrected_pred.min()) / (I_corrected_pred.max() - I_corrected_pred.min() + self.epsilon)
                I_ideal_norm = (I_ideal - I_ideal.min()) / (I_ideal.max() - I_ideal.min() + self.epsilon)
                
                loss = nn.MSELoss()(I_pred_norm, I_ideal_norm)
                intensity_losses.append(loss)
            
            return torch.mean(torch.stack(intensity_losses))
    
    test_loss_fn = TestPhysicalInformedLoss(coeff_weight=1.0, intensity_weight=0.3)
    
    for idx, (I_tensor, coeffs_true) in enumerate(test_loader):
        I_tensor = I_tensor.to(device)
        coeffs_true = coeffs_true.to(device)

        with torch.no_grad():
            coeffs_pred = model(I_tensor)
            
            # 计算PINN损失
            total_loss = test_loss_fn(coeffs_pred, coeffs_true, I_tensor, device)
            
            mse_list.append(total_loss.item())
            
            coeffs_pred_np = coeffs_pred.cpu().numpy()[0]
            coeffs_true_np = coeffs_true.cpu().numpy()[0]
        
        # 每 100 张图输出一次结果
        if idx % 100 == 0:
            print(f"Sample {idx}: MSE = {total_loss.item():.6f}")
            print(f"Predicted Zernike coefficients: {[f'{x:.3f}' for x in coeffs_pred_np[1:15]]}")
            print(f"True Zernike coefficients: {[f'{x:.3f}' for x in coeffs_true_np[1:15]]}\n")

        abs_errors = np.abs(coeffs_pred_np[1:15] - coeffs_true_np[1:15])
        with open(coeffs_file_path, 'a') as f:
            pred_values = [f"{x:.6f}" for x in coeffs_pred_np[:15]]
            f.write("{:<8}\t{:<15}\t{:<12.6f}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\n".format(
                idx, "Predicted", total_loss.item(), *pred_values))
            true_values = [f"{x:.6f}" for x in coeffs_true_np[:15]]
            f.write("{:<8}\t{:<15}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\n".format(
                idx, "True", "", *true_values))
            error_values = [f"{x:.6f}" for x in abs_errors]
            all_error_values = [""] + error_values
            f.write("{:<8}\t{:<15}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\t{:<12}\n".format(
                idx, "Absolute Error", "", *all_error_values))

    overall_mse = np.mean(mse_list)
    print(f"\nTest Mean MSE(Test Loss) = {overall_mse:.6f}.")
    return overall_mse


if __name__ == "__main__":
    test_mse = test()

# tensorboard --logdir=ZernikeNet/logs_z --port=6006
