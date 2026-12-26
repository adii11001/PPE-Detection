import os.path
import time
from functools import partial

import src.utils as utils
import torch
import yaml
from src.dataloaders.dataloader import custom_dataloader
from src.datasets.yoloDataset import YOLODataset
from src.visualization.bbox import draw_bbox
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.transforms import v2
from tqdm import tqdm


def build_ppe_model():
    """
    Adds the PPE head to the pretrained MobileNet V3 model. We have to create a custom classification head for the
    MobileNet v3 model for our dataset which has 10 classes.
    :return: returns ssdlite320_mobilenet_v3_large with default weights and number of classes set to
    number of classes in PPE
    """
    with open("../../../dataset/data.yaml", "r") as f:
        data = yaml.load(f, Loader=yaml.SafeLoader)
    nc = data["nc"]

    model = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT,
    )

    in_channels = det_utils.retrieve_out_channels(
        model=model.backbone,  # The module whose out channels we need
        size=(320, 320),  # The input of mobilenet_v3 large is 320 x 320
    )  # return a list of out channels as there are multiple feature maps

    num_anchors = (
        model.anchor_generator.num_anchors_per_location()
    )  # number of anchors for each feature map
    norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)

    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=nc + 1,
        norm_layer=norm_layer,
    ) # Random initialization of weights in the head.
    return model


def evaluation_pipeline(model, X: torch.Tensor, annotations: dict[str, list]):
    """
    Function to calculate the precision, recall, F1 score, mAP, IoU
    :param annotations: python dictionary
    :param model: ssdlite320_mobilenet_v3_large
    :param X: list(torch.tensor)x
    :return:
    """
    pass

def run_training_loop(model: SSD, epochs: int, train_dataloader: DataLoader, validation_dataloader: DataLoader,
                      optimizer: torch.optim.Optimizer, checkpoint_path: str, freeze_backbone: bool):
    """
    The training loop shared by train_head and train_full. Uses CosineAnnealingLR as LR scheduler and validates after
    every epoch, saving the weights whenever the validation mAP is the best so far.
    1. Set to training mode
    2. Zero gradient
    3. Forward pass
    4. Loss computation
    5. Backward propagation (for parameter x in the model, d(loss) / dx is computed and stored in x.grad)
    6. Optimizer step (updates the value of x using the gradient x.grad)
    :param model: ssdlite320_mobilenet_v3_large
    :param epochs: int
    :param train_dataloader: training dataloader created using custom collate fn
    :param validation_dataloader: validation dataloader created using custom collate fn
    :param optimizer: optimizer holding the parameters that should be trained (and their learning rates)
    :param checkpoint_path: where the best weights (by validation mAP) are saved
    :param freeze_backbone: True -> no gradients for the backbone and its BatchNorm statistics are kept fixed
    :return: log with the average training loss and the time taken for every epoch

    Sources:
    * https://discuss.pytorch.org/t/what-does-the-backward-function-do/9944/2
    * https://www.kaggle.com/code/fitrinabillarahmam/training-mobilenet-ssdlite-v3-large
    * https://docs.pytorch.org/docs/2.14/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html
    """
    model.backbone.requires_grad_(not freeze_backbone)  # False prevents gradient computation during loss.backward()
    cosine_lr_scheduler = lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=epochs
    )
    log = {"loss": [], "time": []}
    max_mAP = -1
    for epoch in range(epochs):
        start_time = time.perf_counter()
        epoch_loss = 0
        prog_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}", leave=False)

        # Training
        model.train()
        if freeze_backbone:
            model.backbone.eval()  # must come after model.train(), otherwise the backbone BatchNorm is back in train mode
        for batch_idx, batch in enumerate(prog_bar):
            images, labels = batch

            # zero gradients for each batch
            optimizer.zero_grad()

            # loss computation
            loss_dict = model(images, labels)
            loss = sum(loss for loss in loss_dict.values())
            epoch_loss += loss.item()

            # backward propagation
            loss.backward()

            # Optimizer step
            optimizer.step()

            prog_bar.set_postfix(loss=f"{loss.item():.4f}")

        cosine_lr_scheduler.step()

        # Validation
        validation_result = validation_pipeline(model, validation_dataloader)
        if validation_result["map"] > max_mAP:
            max_mAP = validation_result["map"]
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            print("BEST MODEL YET SAVED")
        print(validation_result)

        end_time = time.perf_counter()
        avg_loss = epoch_loss / len(train_dataloader)
        time_taken = end_time - start_time
        log["loss"].append(avg_loss)
        log["time"].append(time_taken)
        print(f" Avg loss: {avg_loss} | Time: {time_taken * 1000:.3f}ms")

    # Testing

    model.eval()
    return log


def train_head(model: SSD, epochs: int, train_dataloader: DataLoader, validation_dataloader: DataLoader):
    """
    Trains only the head keeping the backbone frozen. The head is initialized with random values and full training can
    cause the loss gradients which are large and useless to propagate to the pretrained weights damaging them. We must
    freeze the backbone and train only the head.
    :param model: ssdlite320_mobilenet_v3_large
    :param epochs: int
    :param train_dataloader: training dataloader created using custom collate fn
    :param validation_dataloader: validation dataloader created using custom collate fn
    :return: log with the average training loss and the time taken for every epoch
    """
    optimizer = torch.optim.SGD(params=model.head.parameters(), lr=0.01, momentum=0.9)
    return run_training_loop(
        model, epochs, train_dataloader, validation_dataloader, optimizer,
        checkpoint_path="./saved_model_weights/model_fine_tuned_head.pth",
        freeze_backbone=True,
    )


def train_full(model: SSD, epochs: int, train_dataloader: DataLoader, validation_dataloader: DataLoader):
    """
    After the head has been trained, now that the head has meaningful weights, we can start full training.
    Lower lr for the backbone and greater lr for the head as we do not want the pretrained knowledge to fade.
    :param model: ssdlite320_mobilenet_v3_large
    :param epochs: int
    :param train_dataloader: training dataloader created using custom collate fn
    :param validation_dataloader: validation dataloader created using custom collate fn
    :return: log with the average training loss and the time taken for every epoch
    """
    model.load_state_dict(torch.load("./saved_model_weights/model_fine_tuned_head.pth"))
    optimizer = torch.optim.SGD([
        {"params": model.backbone.parameters(), "lr": 1e-3}, # lower lr for backbone
        {"params": model.head.parameters(), "lr": 1e-2}
    ], momentum=0.9)
    return run_training_loop(
        model, epochs, train_dataloader, validation_dataloader, optimizer,
        checkpoint_path="./saved_model_weights/model_fully_fine_tuned.pth",
        freeze_backbone=False,
    )

def validation_pipeline(model: SSD, validation_dataloader: DataLoader, class_names:list[str]=None):
    """
    Complete validation that computes mAP and AP per class
    :param model: SSDLiteMobileNetV3
    :param validation_dataloader: validation data
    :param class_names: names of the class
    :return: dictionary with map_50, map, per_class_ap
    """
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    model.eval()
    with torch.no_grad():
        for images, targets in validation_dataloader:
            preds = model(images)          # list of {"boxes", "scores", "labels"}
            metric.update(preds, targets)  # targets: list of {"boxes", "labels"}
    results = metric.compute()

    # Extract class IDs and their corresponding mAP (IoU=0.50:0.95)
    classes = results["classes"].tolist()
    map_per_class = results["map_per_class"].tolist()

    per_class_ap = {}
    for cls_id, ap in zip(classes, map_per_class):
        name = class_names[cls_id - 1] if class_names else f"class_{cls_id - 1}"
        per_class_ap[name] = ap

    return {
        "map_50": results["map_50"].item(),
        "map": results["map"].item(),
        "per_class_ap": per_class_ap
    }


def inference_engine(model: SSD, X: torch.Tensor, f):
    if not os.path.exists(f):
        raise FileNotFoundError(f"No trained models found at {f}")
    model.load_state_dict(torch.load(f=f))
    return model(X)

if __name__ == "__main__":
    model = build_ppe_model()
    saved_model_path = "./saved_model_weights/model_fully_fine_tuned.pth"
    if os.path.exists(saved_model_path):
        model.load_state_dict(torch.load(saved_model_path))

    transform_pipeline = v2.Compose(
        [v2.ToImage(), v2.ToDtype(dtype=torch.float32, scale=True)]
    )
    train_dataset = YOLODataset(
        root="../../../dataset/train", transforms=transform_pipeline
    )
    validation_dataset = YOLODataset(
        root="../../../dataset/valid", transforms=transform_pipeline
    )
    test_dataset = YOLODataset(
        root="../../../dataset/test", transforms=transform_pipeline
    )
    train_dataloader = custom_dataloader(train_dataset, 4, 0)
    validation_dataloader = custom_dataloader(validation_dataset, 4, 0)
    test_dataloader = custom_dataloader(test_dataset, 4, 0)
    train_head(model, 1, train_dataloader, validation_dataloader)
    train_full(model, 1, train_dataloader, validation_dataloader)

    model.eval()
