# data/

This folder is empty in the repository. Its contents are git-ignored.

| Sub-folder | Created by | Content |
|---|---|---|
| `raw/sartaj/` | `scripts/download_data.sh` | SARTAJ images (`Training/`, `Testing/`), commit `3ea9f4e` |
| `raw/combined/` | `scripts/download_data.sh` | tombackert/brain-tumor repository, commit `f82798c`; images are in `brain-tumor-mri-dataset/` |
| `cache/{sartaj,combined}/` | first call of `mri_reliability.data.load_partition` | `<partition>_224.pt`: uint8 tensors of the grey-scale 224×224 images |

The raw images and the caches are not redistributed: the caches are derived copies of the images. See `docs/DATA.md` for the sources and their licences.
