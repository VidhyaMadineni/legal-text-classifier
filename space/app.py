"""Demo: paste a passage from a judgment (and optionally the cited case), get how the case is treated.

Runs on a Hugging Face Space (CPU) or locally:  python space/app.py   (opens on 127.0.0.1:7860)
MODEL_ID can be a Hub repo id or a local folder.
"""

import os

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Vidhyamadineni/legal-citation-classifier")
MAX_LEN = 512

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, use_kernels=False).eval()

EXAMPLE_TITLE = "House v The King [1936] HCA 40 ; (1936) 55 CLR 499"
EXAMPLE_TEXT = (
    "The principles governing appellate review of a discretionary judgment are well settled. It must appear that some "
    "error has been made in exercising the discretion, for example by acting upon a wrong principle or by mistaking "
    "the facts. We apply those principles here."
)


@torch.no_grad()
def classify(cited_case: str, passage: str):
    passage = (passage or "").strip()
    if not passage:
        return {}
    cited_case = (cited_case or "").strip()
    enc = tok(cited_case, passage, truncation="only_second", max_length=MAX_LEN, return_tensors="pt") if cited_case \
        else tok(passage, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    probs = torch.softmax(model(**enc).logits[0], -1)
    return {model.config.id2label[i]: float(p) for i, p in enumerate(probs)}


demo = gr.Interface(
    fn=classify,
    inputs=[gr.Textbox(label="Cited case (optional)", lines=1),
            gr.Textbox(label="Passage from the judgment around the citation", lines=8)],
    outputs=gr.Label(num_top_classes=5, label="How the judgment treats the cited case"),
    title="Legal Citation Classifier",
    description=("Predicts how an Australian court judgment treats a case it cites (cited, referred to, applied, followed, "
                 "considered, discussed, distinguished, related, approved, affirmed). Fine-tuned Legal-BERT. "
                 "A learning project: not legal advice. Code: github.com/VidhyaMadineni/legal-text-classifier"),
    examples=[[EXAMPLE_TITLE, EXAMPLE_TEXT]],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"))
