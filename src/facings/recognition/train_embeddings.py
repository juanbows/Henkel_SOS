"""Train SKU embedding model."""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError(
        "Custom contrastive/triplet fine-tuning is deferred until an annotated crop "
        "dataset exists (data/processed/recognition/{train,val}/). Until then, SKU "
        "recognition runs on a pretrained timm backbone — see "
        "facings.recognition.index_faiss / classify_crop and "
        "configs/recognition_bootstrap_dinov2.yaml. This script will fine-tune that "
        "backbone via supervised contrastive loss once real crops are available."
    )


if __name__ == "__main__":
    main()
