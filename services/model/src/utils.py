import time

import torch


def compute_iou(rect1: list | torch.Tensor, rect2: list | torch.Tensor):
    """
    Intersection over Union (IoU):
    IoU = Area of intersection / Area of union
    Ranges from 0 to 1 and IoU >= 0.5 is considered good.
    """
    width1 = rect1[2] - rect1[0]
    width2 = rect2[2] - rect2[0]

    height1 = rect1[3] - rect1[1]
    height2 = rect2[3] - rect2[1]

    area_rect1 = width1 * height1
    area_rect2 = width2 * height2

    top_left_x = max(rect1[0], rect2[0])
    top_left_y = max(rect1[1], rect2[1])
    bottom_right_x = min(rect1[2], rect2[2])
    bottom_right_y = min(rect1[3], rect2[3])

    width_is = bottom_right_x - top_left_x
    height_is = bottom_right_y - top_left_y

    intersect_area = max(0, width_is) * max(0, height_is)
    union_area = area_rect1 + area_rect2 - intersect_area

    return intersect_area / union_area

def parameter_calc(model):
    """
    Computes the total size of the model in MB
    :param model: the CNN model for computing the total number of parameters
    :return: (param_size: int, buffer_size: int, size_all_mb: int)
    """
    param_size = 0
    for param in model.parameters():
        param_size += (
            param.nelement() * param.element_size()
        )  # no.of elem * size of each element (4B here)
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024**2
    return param_size, buffer_size, size_all_mb


def latency_calc(model, x=None):
    """
    Computes the latency for inference on each of the input image and returns mean and median latency
    :param model: the CNN model for computing the total number of parameters
    :param x: input tensor (can be None)
    :return: mean and median latency
    """
    if x is None:
        x = [torch.rand(3, 320, 320)]
    model.eval()
    latencies = []
    for _ in range(10):
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(x)
        end = time.perf_counter()
        latencies.append(end - start)
    mean = sum(latencies) / len(latencies)
    median = sorted(latencies)[len(latencies) // 2]
    return mean, median


def write_metrics(model):
    """
    Writes the evaluation metrics into metrics.txt
    :param model: any model
    :return: None
    """
    param_size, buffer_size, model_size = parameter_calc(model)
    mean_lat, med_lat = latency_calc(model)
    with open("metrics.txt", "w") as f:
        f.write(f"Parameters size: {param_size}\n")
        f.write(f"Buffers size: {buffer_size}\n")
        f.write(f"Model size: {model_size:.3f}MB\n")
        f.write(f"Inference mean latency: {mean_lat * 1000:.3f}ms\n")
        f.write(f"Inference median latency: {med_lat * 1000:.3f}ms\n")

def export_to_onnx(model,f="ssdlite320_mobilenet_v3.onnx"):
    """
    Function to convert the model to onnx
    :param f: onnx file name
    :param model: ssdlite320_mobilenet_v3_large
    :return: None
    """
    model.eval()
    input_tensor = torch.rand((1, 3, 64, 64), dtype=torch.float32)

    torch.onnx.export(
        model=model,
        args=input_tensor,
        f=f,
        input_names=["input"],
        dynamo=False,  # supporting model export using TorchDynamo
    )
    print("Model exported to onnx")
