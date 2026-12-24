import shutil
from pathlib import Path

from torch.hub import download_url_to_file

URL = "https://assets.supervisely.com/remote/eyJsaW5rIjogInMzOi8vc3VwZXJ2aXNlbHktZGF0YXNldHMvMzA3N19CREQxMDBLOiBJbWFnZXMgMTBLL2JkZDEwMGs6LWltYWdlcy0xMGstRGF0YXNldE5pbmphLnRhciIsICJzaWciOiAiaEtkMzdMVmNCOVIrdVRTRXRSRWp3S1YvYVNEbGQ1aXdPVjYvZ01xVk5oWT0ifQ=="


def main():
    Path("datasets").mkdir(exist_ok=True)
    download_url_to_file(URL, "datasets/bdd100k:-images-10k.tar")
    shutil.unpack_archive(
        "datasets/bdd100k:-images-10k.tar", "datasets/bdd100k:-images-10k"
    )


if __name__ == "__main__":
    main()
