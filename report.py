import json
from pathlib import Path

print(f"{'model':<27}{'test set':<20}{'F1':>7}{'flag-all':>10}{'IoU':>7}{'AUC':>7}{'FP area':>9}")
for f in sorted((Path(__file__).parent / "runs").glob("*/*/eval_*.json")):
    r = json.loads(f.read_text())
    print(f"{f.parts[-3] + '/' + f.parts[-2]:<27}{f.stem[5:]:<20}{r['f1']:>7.3f}{r['f1_flag_everything']:>10.3f}"
          f"{r['iou']:>7.3f}{r['image_auc']:>7.3f}{r['fp_area']:>9.3f}")
