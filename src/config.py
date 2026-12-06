"""Paths and constants. No Google Drive paths: set DATA_DIR / OUT_DIR as environment variables
(or edit the defaults). Everything that the notebooks wrote to project_dir is written to OUT_DIR here."""
import os, torch
DATA_DIR = os.environ.get("DATA_DIR", "./data")   # CT images + data/splits
OUT_DIR  = os.environ.get("OUT_DIR",  "./out")    # checkpoints, sweeps, metrics written by the scripts
project_dir = OUT_DIR                              # name used inside the extracted functions
os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["Normal", "Cyst", "Tumor", "Stone"]
CMAP = {"Normal": 0, "Cyst": 1, "Tumor": 2, "Stone": 3}
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]
TAG = "_augf"   # checkpoint tag of the main runs; "_augf_rand" for the random-split baselines
