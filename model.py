# This is our tools for building neural networks
import torch.nn as nn
# This gives us access to existing models like ResNet18
from torchvision import models

from config import DEVICE

'''
This is we define our model
We are using ResNet18 with transfer learning
Transfer learning just means we are taking a model thats already been trained on one large dataset
and reusing it for a different task, instead of starting from scratch

We start from weights that are pretrained on ImageNet
freeze the backbone (every layer but the final) and replace the final layer to output our 2 classes
This makes it take much less data and training time compared to training from scratch
'''
def build_model(num_classes=2, freeze_backbone=True):
    # This is how we load ResNet18, the convolutional network designed for image recognition
    # The weights = part is just defining the set of weights we are starting with
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # This is how we freeze all the layers but the final
    if freeze_backbone:
        for param in model.parameters():
            # So for each of the models learnable parameters such as the weights and biases,
            # dont calculate the gradient for them so the optimizer wont update them during training
            param.requires_grad = False

    '''
    I'll just explain the next two lines in one big comment

    for num_features =
    model.fc is the models final layer
    .in_features tells us how many inputs that layer recieves, in ResNet18 thats 512
    So basically we're just saying how many features the model gives us to make its final decision
    This means before the model makes its final decision, it extracts 512 pieces of information about what it sees (features)
    In the end all this is doing is saying how many pieces of information the final layer recieves before it decides what
    class the image belongs to
    
    for model.fc =
    nn.Linear() creates a new layer
    num_features is the number of inputs aka 512 from the last line
    num_classes is how many categories we want (2)
    So we're replacing ResNet18's final layer which normally predicts 1000 ImageNet categories,
    with one that predicts our 2 categories
    '''
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    # This moves the model to either the cpu or gpu, ready to be user for training or predicting
    return model.to(DEVICE)

'''
These are the models we can compare against
Instead of building our own this is just going to load an already existing model from torchvision
Its going to get the same treatment as ours with it being pretrained on ImageNet, having its backbone frozen, and final layer replaced
with the 2 class layer we are using for the ResNet one
So the only difference between the models will be the architecture
'''
COMPARISON_NAMES = {
    "densenet121": "DenseNet121",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v2": "MobileNetV2",
}

def build_comparison_model(arch="densenet121", num_classes=2):
    if arch == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    elif arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    elif arch == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"unknown comparison model: {arch}, pick one of {list(COMPARISON_NAMES)}")

    # freeze everything, new final layer is created after this
    for param in model.parameters():
        param.requires_grad = False

    if arch == "densenet121":
        # This replaces the original classification layer with our 2 classes
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        # Head is the new classification layer and target_layer is the last feature extraction layer for the gradcam
        head, target_layer = model.classifier, model.features[-1]
    elif arch == "resnet50":
        # Replace ResNet original fully connected layer with our new one for 2 classes
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        # layer 4 is the final stage for ResNet and has the more advanced features which is why we get the last layer from that
        head, target_layer = model.fc, model.layer4[-1]
    else:
        # other archs get replace with a linear layer
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        head, target_layer = model.classifier[-1], model.features[-1]

    model = model.to(DEVICE)
    # returns the modified model, parameters of the new layer, and target layer for gradcam
    return model, list(head.parameters()), target_layer