# gpt_download.py
"""
--------------------------------------------------------------------------------
GPT-2 checkpoint downloader (TensorFlow) + weight loader.
This module downloads the original OpenAI GPT-2 TensorFlow checkpoint files
and loads all variables into a nested NumPy dictionary structure.
It is used as a preprocessing step before mapping the weights into a PyTorch model.
--------------------------------------------------------------------------------
"""
import os
import json
import numpy as np
import requests
import tensorflow as tf
from tqdm import tqdm


def download_and_load_gpt2(model_size="124M", models_dir="gpt2"):
    """
    Download OpenAI GPT-2 TensorFlow checkpoints and load them into NumPy arrays.
    Returns:
        settings : dict loaded from hparams.json
        params   : nested dict with all weights
    """

    allowed_sizes = ("124M", "355M", "774M", "1558M")
    if model_size not in allowed_sizes:
        raise ValueError(f"Model size not in {allowed_sizes}")

    model_dir = os.path.join(models_dir, model_size)

    base_url = "https://openaipublic.blob.core.windows.net/gpt-2/models"
    backup_base_url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2"

    # TF checkpoint + tokenizer assets + hyperparameters
    filenames = [
        "checkpoint",
        "encoder.json",
        "hparams.json",
        "model.ckpt.data-00000-of-00001",
        "model.ckpt.index",
        "model.ckpt.meta",
        "vocab.bpe",
    ]

    os.makedirs(model_dir, exist_ok=True)

    for filename in filenames:
        file_url = os.path.join(base_url, model_size, filename)
        backup_url = os.path.join(backup_base_url, model_size, filename)
        file_path = os.path.join(model_dir, filename)

        download_file(file_url, file_path, backup_url=backup_url)
    # Resolve the latest checkpoint prefix
    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    if tf_ckpt_path is None:
        raise FileNotFoundError(f"TensorFlow checkpoint not found in {model_dir}")

    settings_path = os.path.join(model_dir, "hparams.json")
    settings = json.load(open(settings_path, "r", encoding="utf-8"))

    params = load_gpt2_params_from_tf_ckpt(tf_ckpt_path, settings)

    return settings, params


def download_file(url, destination, backup_url=None):
    """
    Download a file with progress bar.
    """

    def _attempt_download(download_url):
        r = requests.get(download_url, stream=True, timeout=60)
        r.raise_for_status()

        total = int(r.headers.get("Content-Length", 0))

        if os.path.exists(destination):
            local = os.path.getsize(destination)
            if total and total == local:
                print(f"File already exists: {destination}")
                return True

        block_size = 1024

        desc = os.path.basename(download_url)
        with tqdm(total=total, unit="iB", unit_scale=True, desc=desc) as pbar:
            with open(destination, "wb") as f:
                for chunk in r.iter_content(chunk_size=block_size):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        return True

    try:
        if _attempt_download(url):
            return
    except requests.exceptions.RequestException:
        if backup_url:
            print(f"Primary failed → trying backup {backup_url}")
            if _attempt_download(backup_url):
                return

        raise RuntimeError(f"Failed to download {url}")


"""
Load all GPT-2 parameters from TensorFlow checkpoint into NumPy arrays.
"""
def load_gpt2_params_from_tf_ckpt(ckpt_path, settings):

    params = {"blocks": [{} for _ in range(settings["n_layer"])]}

    for name, _ in tf.train.list_variables(ckpt_path):

        array = np.squeeze(tf.train.load_variable(ckpt_path, name))

        parts = name.split("/")[1:]  # drop "model"

        target = params

        if parts[0].startswith("h"):
            layer_num = int(parts[0][1:])
            target = params["blocks"][layer_num]

        for key in parts[1:-1]:
            target = target.setdefault(key, {})

        target[parts[-1]] = array

    return params
