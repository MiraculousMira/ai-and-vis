# Inspired by https://towardsdatascience.com/grad-cam-from-scratch-with-pytorch-hooks/

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


class GradCam:
    """"Class for GradCam Visualisations"""
    def __init__(self, model, mean, std, alpha=0.5):
        """
        Args:
            model (torch.nn.Module): pytorch model 
            mean (list[float]): Mean used to normalize inputs
            std (list[float]): STD used to normalize inputs
            alpha (float): Heatmap opacity. Defaults to 0.5
        """
        self.model = model.eval()
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.alpha = alpha

    def __call__(self, x, layer, class_idx=None):
        """Compute GradCam visualisation for one image.

        Args:
            x (torch.Tensor): Preprocessed image of shape (3, H, W)
            layer (str): Name of the layer to inspect, e.g. "layer4".
            class_idx (int, optional): Class to explain. Defaults to the predicted class.

        Returns:
            torch.Tensor: image of shape (3, H, W) with values in [0, 1].
        """
        layer = self.model.get_submodule(layer)
        saved = {}

        def forward_hook(module, inputs, output):
            saved["activations"] = output.detach()

        def backward_hook(module, grad_input, grad_output):
            saved["gradients"] = grad_output[0].detach()

        h1 = layer.register_forward_hook(forward_hook)
        h2 = layer.register_full_backward_hook(backward_hook)

        inp = x.unsqueeze(0).clone().requires_grad_(True) # Add batch dimension
        scores = self.model(inp)

        if class_idx is None:
            class_idx = scores.argmax().item() # Default to predicted class

        self.model.zero_grad()
        scores[0, class_idx].backward()

        h1.remove()
        h2.remove()

        weights = saved["gradients"].mean(dim=(2, 3), keepdim=True)  # (1, 2048, 1, 1)
        cam = (weights * saved["activations"]).sum(dim=1, keepdim=True)  # (1, 1, 7, 7)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[1:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu()
        cam = cam / cam.max().clamp(min=1e-8) # Scale to [0, 1]

        img = (x.cpu() * self.std + self.mean).clamp(0, 1)
        heat = plt.get_cmap("jet")(cam.numpy())[:, :, :3]
        heat = torch.from_numpy(heat).float().permute(2, 0, 1)

        return (1 - self.alpha) * img + self.alpha * heat