import os
import json
import html
import requests
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from insightface.app import FaceAnalysis

st.set_page_config(
    page_title="RENDEZVOUS '26 — AI Photo Finder",
    page_icon="📸",
    layout="wide",
)

NPZ_PATH = "fest_faces_index.npz"
META_PATH = "fest_faces_meta.json"

# ഫയൽ 25MB-ൽ കൂടുതലായി Hugging Face Static Space-ൽ ഇട്ടാൽ മാത്രം ആ Direct URL-കൾ ഇവിടെ നൽകുക
NPZ_URL = ""
META_URL = ""


def ensure_file(local_path, url):
    if os.path.exists(local_path):
        return True
    if not url:
        return False
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    with open(local_path, "wb") as f:
        f.write(r.content)
    return True


@st.cache_resource(show_spinner="⚙️ AI മോഡലും ഫോട്ടോ ഡാറ്റാബേസും ലോഡ് ചെയ്യുന്നു...")
def load_resources():
    has_npz = ensure_file(NPZ_PATH, NPZ_URL)
    has_meta = ensure_file(META_PATH, META_URL)
    if not (has_npz and has_meta):
        return None, None, [], 0

    raw_emb = np.atleast_2d(np.load(NPZ_PATH)["embeddings"].astype(np.float32))
    norms = np.linalg.norm(raw_emb, axis=1, keepdims=True)
    embeddings = raw_emb / np.maximum(norms, 1e-8)

    with open(META_PATH, "r", encoding="utf-8") as f:
        saved = json.load(f)
    faces_meta = saved.get("faces", [])
    total_photos = len(saved.get("scanned_ids", [])) or len({m["id"] for m in faces_meta})

    # RAM കുറയ്ക്കാൻ detection + recognition മാത്രം ലോഡ് ചെയ്യുന്നു
    face_app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    face_app.prepare(ctx_id=-1, det_size=(640, 640))
    return face_app, embeddings, faces_meta, total_photos


face_app, embeddings, faces_meta, total_photos = load_resources()

st.markdown(
    """
<style>
.rf-header { text-align:center; padding: 6px 0 14px 0; }
.rf-header h1 { margin:0; font-size: 28px; font-weight: 800; }
.rf-header p { margin:6px 0 0 0; opacity: 0.8; font-size: 15px; }
.rf-summary { padding:12px 16px; margin:16px 0; border-radius:12px; background:#ecfdf5; border:1px solid #10b981; color:#065f46; font-weight:600; text-align:center; font-size:15px; }
.rf-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(175px, 1fr)); gap:14px; }
.rf-card { border-radius:12px; overflow:hidden; background:#ffffff; border:1px solid #e5e7eb; box-shadow:0 2px 8px rgba(0,0,0,0.06); display:flex; flex-direction:column; }
.rf-img-wrap { position:relative; display:block; width:100%; aspect-ratio:4/3; background:#f3f4f6; overflow:hidden; }
.rf-img-wrap img { width:100%; height:100%; object-fit:cover; display:block; }
.rf-badge { position:absolute; top:8px; right:8px; background:rgba(17,24,39,0.78); color:#ffffff; font-size:11px; font-weight:600; padding:3px 8px; border-radius:999px; }
.rf-meta { padding:10px; display:flex; flex-direction:column; gap:8px; }
.rf-folder { font-size:12px; color:#4b5563; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.rf-actions { display:flex; gap:6px; }
.rf-btn { flex:1; text-align:center; padding:6px 8px; border-radius:8px; font-size:12px; font-weight:600; text-decoration:none !important; }
.rf-view { background:#f3f4f6; color:#111827 !important; }
.rf-dl { background:#059669; color:#ffffff !important; }
</style>
""",
    unsafe_allow_html=True,
)

sub_text = (
    f"ആകെ <b>{total_photos:,}</b> ഫെസ്റ്റ് ഫോട്ടോകളിൽ നിന്ന് നിമിഷങ്ങൾക്കുള്ളിൽ നിങ്ങളുടെ ഫോട്ടോകൾ കണ്ടെത്താം."
    if face_app is not None
    else "⏳ ഫോട്ടോ ഇൻഡെക്സ് ഫയലുകൾ അപ്‌ലോഡ് ചെയ്യാനായി കാത്തിരിക്കുന്നു..."
)

st.markdown(
    f'<div class="rf-header"><h1>📸 RENDEZVOUS \'26 — AI Photo Finder</h1><p>{sub_text}</p></div>',
    unsafe_allow_html=True,
)

if face_app is None:
    st.warning("`fest_faces_index.npz`, `fest_faces_meta.json` എന്നീ 2 ഫയലുകൾ Repository-ൽ അപ്‌ലോഡ് ചെയ്യുക.")
    st.stop()

tab_upload, tab_cam = st.tabs(["📤 ഫോട്ടോ അപ്‌ലോഡ് ചെയ്യുക", "📷 ക്യാമറ സെൽഫി"])
uploaded_file = None
with tab_upload:
    f1 = st.file_uploader("നിങ്ങളുടെ വ്യക്തമായ ഒരു ഫോട്ടോ തിരഞ്ഞെടുക്കുക", type=["jpg", "jpeg", "png", "webp"])
    if f1 is not None:
        uploaded_file = f1
with tab_cam:
    f2 = st.camera_input("ഒരു സെൽഫി എടുക്കുക")
    if f2 is not None:
        uploaded_file = f2

threshold = st.slider(
    "Match Accuracy (കുറച്ചാൽ കൂടുതൽ ഫോട്ടോകൾ കിട്ടും, കൂട്ടിയാൽ കൃത്യത കൂടും)",
    min_value=0.30,
    max_value=0.60,
    value=0.40,
    step=0.02,
)

if uploaded_file is not None:
    col1, col2 = st.columns([1, 3])
    pil_img = Image.open(uploaded_file).convert("RGB")
    with col1:
        st.image(pil_img, caption="അപ്‌ലോഡ് ചെയ്ത ഫോട്ടോ", use_container_width=True)

    with st.spinner("🔍 6,977 ഫോട്ടോകളിൽ നിങ്ങളുടെ മുഖം തിരയുന്നു..."):
        img_rgb = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        h, w = img_bgr.shape[:2]
        if max(h, w) > 1280:
            scale = 1280 / max(h, w)
            img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))

        faces = face_app.get(img_bgr)
        if not faces:
            st.error("😕 ഈ ഫോട്ടോയിൽ മുഖം വ്യക്തമായി കണ്ടെത്താനായില്ല. നല്ല വെളിച്ചമുള്ള, നേരെ നോക്കുന്ന മറ്റൊരു ഫോട്ടോ ശ്രമിച്ചു നോക്കൂ.")
            st.stop()

        main_face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )
        query_emb = main_face.normed_embedding.astype(np.float32)
        query_emb = query_emb / max(float(np.linalg.norm(query_emb)), 1e-8)

        scores = embeddings @ query_emb
        matched_indices = np.where(scores >= threshold)[0]

        if len(matched_indices) == 0:
            st.warning("🔍 മാച്ച് ചെയ്യുന്ന ഫോട്ടോകളൊന്നും കണ്ടെത്തിയില്ല. മുകളിലെ Match Accuracy സ്ലൈഡർ 0.34–0.36 ആക്കി കുറച്ച് വീണ്ടും നോക്കൂ.")
            st.stop()

        best_per_photo = {}
        for idx in matched_indices:
            meta = faces_meta[int(idx)]
            fid = meta["id"]
            score = float(scores[int(idx)])
            if fid not in best_per_photo or score > best_per_photo[fid]["score"]:
                best_per_photo[fid] = {
                    "id": fid,
                    "name": meta.get("name", "Photo"),
                    "folder": meta.get("folder", "Fest"),
                    "score": score,
                }

        results = sorted(best_per_photo.values(), key=lambda x: x["score"], reverse=True)
        total_found = len(results)
        shown_results = results[:120]

        cards = []
        for item in shown_results:
            fid = html.escape(item["id"])
            folder = html.escape(item["folder"])
            pct = min(99, int(round(item["score"] * 100)))
            thumb_url = f"https://drive.google.com/thumbnail?id={fid}&sz=w800"
            view_url = f"https://drive.google.com/file/d/{fid}/view"
            dl_url = f"https://drive.google.com/uc?export=download&id={fid}"

            cards.append(
                f'<div class="rf-card">'
                f'<a href="{view_url}" target="_blank" rel="noopener noreferrer" class="rf-img-wrap">'
                f'<img src="{thumb_url}" loading="lazy" alt="Fest Photo" />'
                f'<span class="rf-badge">{pct}% Match</span>'
                f'</a>'
                f'<div class="rf-meta">'
                f'<div class="rf-folder" title="{folder}">📁 {folder}</div>'
                f'<div class="rf-actions">'
                f'<a href="{view_url}" target="_blank" rel="noopener noreferrer" class="rf-btn rf-view">👁️ View</a>'
                f'<a href="{dl_url}" target="_blank" rel="noopener noreferrer" class="rf-btn rf-dl">⬇️ HD</a>'
                f'</div></div></div>'
            )

        extra_note = " (ആദ്യ 120 എണ്ണം കാണിക്കുന്നു)" if total_found > 120 else ""
        st.markdown(
            f'<div class="rf-summary">🎉 ആകെ {total_found} ഫോട്ടോകൾ കണ്ടെത്തി!{extra_note}</div>'
            f'<div class="rf-grid">{"".join(cards)}</div>',
            unsafe_allow_html=True,
        )
