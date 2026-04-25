import torch
import torchvision.models as models

class ModelLoader:
    """Loads pre-trained backbones for feature extraction and attack optimization."""
    @staticmethod
    def load(model_name: str):
        if model_name == "ResNet18":
            return models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        elif model_name == "ResNet50":
            return models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        elif model_name == "VGG16":
            return models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        elif model_name == "MobileNetV2":
            return models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        else:
            raise ValueError(f"Model {model_name} is not supported.")