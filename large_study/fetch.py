import hashlib
import urllib.request
from pathlib import Path
p=Path("/opt/gpt2-large.safetensors")
rev="32b71b12589c2f8d625668d2335a01cac3249519"
urllib.request.urlretrieve(f"https://huggingface.co/openai-community/gpt2-large/resolve/{rev}/model.safetensors",p)
with p.open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()=="5f47f3e12f91cd33b662ce7e433b6150ad5512b5884a2cee961b50e9c3bbebce"
