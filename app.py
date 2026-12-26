from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

from evaluate import load
from predict import COLOURS, analyse

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load(Path(__file__).parent / "runs/stage3/dual_unet_balanced/best.pt", dev)


def run(img, thr):
    if img is None:
        raise gr.Error("Upload a photograph first.")
    r = analyse(model, img, dev, thr)
    heat = cv2.applyColorMap((r["heat"] * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    text = f"**Suspicion score: {r['score']:.2f}** (0 to 1, not a calibrated probability)\n\n" + "\n".join(
        f"- {k}: {v:.1%} of the image" for k, v in r["area"].items())
    return r["mask"].astype(np.uint8) * 255, r["overlay"], heat, text


swatch = " ".join(f'<span style="background:rgb{tuple(int(v) for v in COLOURS[i])};padding:0 .7em;margin:0 .3em 0 1em"></span>{n}'
                  for i, n in ((1, "inserted"), (2, "removed"), (3, "altered background")))
with gr.Blocks(title="Image manipulation localization") as demo:
    gr.Markdown("# Image manipulation localization\nUpload the original file. Screenshots and "
                "messaging apps recompress images and weaken the evidence. The result is a lead to check, not proof.")
    gr.HTML(swatch)
    with gr.Row():
        inp = gr.Image(type="numpy", label="Photograph")
        ov = gr.Image(label="Overlay by type")
    with gr.Row():
        mk = gr.Image(label="Manipulation mask")
        ht = gr.Image(label="Suspicion heatmap")
    thr = gr.Slider(0.1, 0.9, 0.5, step=0.05, label="Mask threshold")
    btn, txt = gr.Button("Analyse", variant="primary"), gr.Markdown()
    btn.click(run, [inp, thr], [mk, ov, ht, txt])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
