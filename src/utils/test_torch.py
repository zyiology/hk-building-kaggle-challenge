# script to check if torch is installed as CUDA or CPU
def is_torch_cuda():
    """
    Check if PyTorch is installed with CUDA support.
    Returns True if CUDA is available, False otherwise.
    """
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    if is_torch_cuda():
        print("PyTorch is installed with CUDA support.")
    else:
        print("PyTorch is installed without CUDA support or not installed at all.")
