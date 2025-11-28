import sys
import subprocess
import os

def install_requirements():
    """Cài đặt tất cả dependencies cần thiết"""
    
    requirements = [
        "torch>=2.0.0",
        "transformers>=4.30.0", 
        "accelerate>=0.20.0",
        "tqdm>=4.65.0",
        "psutil>=5.9.0",
        "sentencepiece>=0.1.99",
        "protobuf>=3.20.0",
        "requests>=2.25.0"
    ]
    
    print(" Đang cài đặt dependencies...")
    
    for package in requirements:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f" {package} - thành công")
        except subprocess.CalledProcessError:
            print(f" {package} - thất bại")
    
    print("\n Cài đặt hoàn tất!")

if __name__ == "__main__":
    install_requirements()