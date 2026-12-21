import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ==========================================
# 1. Configuration
# ==========================================

PDT = Path(
    "../../datasets/PDT/PDT dataset/"
    "PDT dataset/LL/YOLO_txt/test"
)

IMAGES = PDT / "images"
LABELS = PDT / "labels"

OUTPUT = Path("runs/size_evaluation")
OUTPUT.mkdir(parents=True, exist_ok=True)

GT_JSON = OUTPUT / "pdt_test_coco.json"

MODELS = {
    "CIoU": Path(
        "runs/val/ciou_json/best_predictions.json"
    ),
    "Wise-IoU v3": Path(
        "runs/val/wiou_json/best_predictions.json"
    )
}


# ==========================================
# 2. Conversion YOLO vers COCO
# ==========================================

def convert_annotations():

    coco = {
        "info": {"description": "PDT Test Dataset"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 0, "name": "unhealthy"}
        ]
    }

    counts = {
        "Small": 0,
        "Medium": 0,
        "Large": 0
    }

    annotation_id = 1

    for image_path in sorted(IMAGES.iterdir()):

        if image_path.suffix.lower() not in (
            ".jpg", ".jpeg", ".png", ".bmp"
        ):
            continue

        # Meme image exclue pendant val.py
        if image_path.name == "images_(17)_0025.jpg":
            print("Image invalide exclue :", image_path.name)
            continue

        label_path = LABELS / (
            image_path.stem + ".txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        with Image.open(image_path) as img:
            width, height = img.size

        image_id = (
            int(image_path.stem)
            if image_path.stem.isnumeric()
            else image_path.stem
        )

        coco["images"].append({
            "id": image_id,
            "file_name": image_path.name,
            "width": width,
            "height": height
        })

        # Les fichiers vides correspondent
        # aux images sans arbres malades.
        lines = label_path.read_text().splitlines()

        for line in lines:

            if not line.strip():
                continue

            cls, xc, yc, w, h = map(
                float, line.split()
            )

            assert cls == 0
            assert min(xc, yc, w, h) >= 0
            assert max(xc, yc, w, h) <= 1
            assert w > 0 and h > 0

            # Coordonnees normalisees vers pixels
            bw = w * width
            bh = h * height

            x = xc * width - bw / 2
            y = yc * height - bh / 2

            area = bw * bh

            # Categorie de taille
            if area < 32 ** 2:
                counts["Small"] += 1
            elif area < 96 ** 2:
                counts["Medium"] += 1
            else:
                counts["Large"] += 1

            coco["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": int(cls),
                "bbox": [x, y, bw, bh],
                "area": area,
                "iscrowd": 0
            })

            annotation_id += 1

    # Verification du meme ensemble de test
    assert len(coco["images"]) == 566
    assert len(coco["annotations"]) == 11557

    with open(GT_JSON, "w", encoding="utf-8") as f:
        json.dump(coco, f)

    print("\n=== Dataset de test ===")
    print("Images :", len(coco["images"]))
    print("Annotations :", len(coco["annotations"]))

    print("\nDistribution par taille :")

    for size, count in counts.items():
        percentage = 100 * count / 11557
        print(f"{size}: {count} ({percentage:.2f} %)")

    return counts


# ==========================================
# 3. Evaluation COCO
# ==========================================

def evaluate_model(name, prediction_path):

    print(f"\n=== Evaluation : {name} ===")

    ground_truth = COCO(str(GT_JSON))
    predictions = ground_truth.loadRes(
        str(prediction_path)
    )

    evaluator = COCOeval(
        ground_truth,
        predictions,
        "bbox"
    )

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = evaluator.stats

    return {
        "Model": name,
        "AP": stats[0],
        "AP50": stats[1],
        "AP75": stats[2],
        "AP Small": stats[3],
        "AP Medium": stats[4],
        "AP Large": stats[5],
        "AR Small": stats[9],
        "AR Medium": stats[10],
        "AR Large": stats[11]
    }


# ==========================================
# 4. Comparaison des deux modeles
# ==========================================

def compare_models():

    results = []

    for name, path in MODELS.items():
        results.append(
            evaluate_model(name, path)
        )

    df = pd.DataFrame(results)
    df = df.set_index("Model").T

    # -1 signifie une metrique non disponible
    df = df.mask(df < 0)

    # Conversion en pourcentage
    df = df * 100

    df["Difference (pts)"] = (
        df["Wise-IoU v3"] - df["CIoU"]
    )

    print("\n=== Comparaison finale (%) ===")
    print(df.round(3).to_string())

    df.to_csv(
        OUTPUT / "comparison_sizes.csv",
        float_format="%.4f"
    )

    return df


# ==========================================
# 5. Graphique comparatif
# ==========================================

def plot_results(df):

    metrics = [
        "AP Small",
        "AP Medium",
        "AP Large",
        "AR Small",
        "AR Medium",
        "AR Large"
    ]

    ax = df.loc[
        metrics, ["CIoU", "Wise-IoU v3"]
    ].plot(
        kind="bar",
        figsize=(11, 6),
        rot=0,
        color=["#64748B", "#2563EB"],
        width=0.7
    )

    ax.set_title(
        "Detection Performance by Object Size"
    )

    ax.set_ylabel("Performance (%)")
    ax.set_ylim(0, 110)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            fontsize=9,
            padding=3
        )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "comparison_sizes.png",
        dpi=300,
        facecolor="white"
    )

    plt.close()


# ==========================================
# 6. Execution
# ==========================================

if __name__ == "__main__":

    convert_annotations()

    results = compare_models()

    plot_results(results)

    print("\nEvaluation terminee avec succes.")
    print("Resultats sauvegardes dans :", OUTPUT)