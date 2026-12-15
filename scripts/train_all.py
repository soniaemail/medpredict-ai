"""Train and register every model (tabular risk models + imaging CNN/U-Net) and build the RAG index.

Usage:
    python scripts/train_all.py                      # tabular models on a synthetic cohort
    python scripts/train_all.py --data cohort.csv    # on your own labelled dataset
    python scripts/train_all.py --imaging --rag      # + imaging models + PubMed index
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medpredict import DISEASE_LABELS, DISEASES  # noqa: E402
from medpredict.data.cleaning import CleaningPipeline  # noqa: E402
from medpredict.data.ingestion import load_file  # noqa: E402
from medpredict.data.synthetic import generate_cohort  # noqa: E402
from medpredict.ml.models import available_models  # noqa: E402
from medpredict.ml.pipeline import train_disease_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="Labelled dataset (CSV/Excel/Parquet). Default: synthetic cohort")
    ap.add_argument("--n", type=int, default=8000, help="Synthetic cohort size")
    ap.add_argument("--models", nargs="*", default=None, help=f"Subset of {available_models()}")
    ap.add_argument("--diseases", nargs="*", default=list(DISEASES))
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--imaging", action="store_true", help="Also train the CNN classifier + U-Net")
    ap.add_argument("--rag", action="store_true", help="Also build the PubMed knowledge base")
    args = ap.parse_args()

    df = load_file(args.data)[0] if args.data else generate_cohort(args.n)
    df, rep = CleaningPipeline().run(df)
    print(f"Dataset: {len(df):,} rows · cleaning: {'; '.join(rep.steps)}")

    for d in args.diseases:
        t0 = time.time()
        r = train_disease_model(df, d, models=args.models, cv_folds=args.cv)
        m = r.test_metrics
        print(f"✔ {DISEASE_LABELS[d]:<26} best={r.best_model:<20} AUC={m['roc_auc']:.3f} "
              f"[{m['roc_auc_ci'][0]:.3f}-{m['roc_auc_ci'][1]:.3f}] sens={m['sensitivity']:.2f} "
              f"spec={m['specificity']:.2f} brier={m['brier']:.3f} v{r.version} ({time.time() - t0:.0f}s)")

    if args.imaging:
        from medpredict.vision.train import train_phantom_classifier, train_phantom_unet

        print("CNN val accuracy:", round(train_phantom_classifier()["best_val_metric"], 3))
        res = train_phantom_unet()
        print("U-Net val Dice:", round(res["best_val_metric"], 3), "IoU:", round(res["val_iou"], 3))

    if args.rag:
        from medpredict.genai.rag import KnowledgeBase

        kb = KnowledgeBase()
        print("PubMed articles added:", kb.build_from_pubmed())


if __name__ == "__main__":
    main()
