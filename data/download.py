"""Download the two public dataset mirrors from Hugging Face into data/.
Kvasir-SEG: kowndinya23/Kvasir-SEG (parquet). CVC-ClinicDB: berkaytrhn/cvc-clinicdb (PNG)."""
import pathlib

from huggingface_hub import hf_hub_download, snapshot_download

D = pathlib.Path(__file__).resolve().parent
for f in ["data/train-00000-of-00001-7a33e3aba9046bad.parquet", "data/validation-00000-of-00001-4d65c2d2950bdc96.parquet"]:
    hf_hub_download("kowndinya23/Kvasir-SEG", f, repo_type="dataset", local_dir=D / "hf")
snapshot_download("berkaytrhn/cvc-clinicdb", repo_type="dataset", local_dir=D / "cvc")
print("data ready in data/hf and data/cvc")
