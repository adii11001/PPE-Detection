from pathlib import Path

import torch
import torchvision.datasets
from src.datasets.yoloDataset import YOLODataset
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from tqdm import tqdm


def custom_collate_fn(batch):
    """
    The default collate_fn demands the both the tensors in the batch be of the same dimensions. We write this collate
    function to break this rule and create a batch with tensors of different dimensions.
    :param batch: Batch is a list of dataset[idx: idx + batch_size] ((image, label))
    :return: return
    """
    batched_image_tensor = []
    batched_label_list = []
    for image, label in batch:
        batched_image_tensor.append(image)
        batched_label_list.append(label) # {labels: list, bounding_box: list}
    batched_image_tensor = torch.stack(batched_image_tensor)

    return batched_image_tensor, batched_label_list

def custom_dataloader(dataset: torchvision.datasets.VisionDataset,
                      batch_size: int,
                      num_workers: int=0):
    return DataLoader(dataset=dataset,
                      batch_size=batch_size,
                      num_workers=num_workers,
                      shuffle=True,
                      collate_fn=custom_collate_fn)


if __name__ == "__main__":
    transforms_pipeline = v2.Compose(
        [
            v2.Resize((224, 224)),
            v2.RandomHorizontalFlip(),
            v2.ToImage(), # Converts PIL image, plain tensor to torchvision's Image tensor
            v2.ToDtype(torch.float32, scale=True), # ToImage() converts to uint8 (0-255) this converts to float32 (0-1)
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset_path = Path(
        "C:/Users/admin/Desktop/git/PPE-Detection/services/model/dataset"
    )
    train_dataset = YOLODataset(
        root=f"{dataset_path}/train", transforms=transforms_pipeline
    )
    test_dataset = YOLODataset(
        root=f"{dataset_path}/test", transforms=transforms_pipeline
    )

    print("Len of training dataset:", len(train_dataset))

    train_dataloader = custom_dataloader(
        dataset=train_dataset, batch_size=4, num_workers=0
    )

    test_dataloader = custom_dataloader(
        dataset=test_dataset, batch_size=4, num_workers=0
    )

    pbar = tqdm(train_dataloader, desc="Training", unit="batch")

    for batch_idx, batch in enumerate(pbar): # batch: [[image_tensors * 4], [{label, boxes} * 4]]
        if batch_idx % 10 == 0:
            pbar.set_postfix(
                {
                    "Batch": batch_idx,
                    "Shape": list(batch[0].shape),  # clean look: [4, 3, 224, 224]
                }
            )
